"""The character's voice for the video avatar: Chatterbox Multilingual (Resemble AI, MIT, 0.5B; English, Chinese and 21 more).

It runs in its own Python inside the FlashHead image (/opt/voice: it pins torch 2.6 and transformers 5, FlashHead
needs torch 2.7 and transformers 4), as a worker process on the same GPU. flashhead_stream.py starts it and sends
requests over a local connection:
    {"reference": wav bytes}    the timbre, cloned from a clip (the app's Kokoro voice reading a few sentences)
                                -> ("ok", None)
    {"text", "language", "exaggeration", "cfg"}    -> (16-bit mono PCM bytes, sample rate), in the last timbre set
    the same with "stream": True    -> ("piece", PCM bytes, sample rate, last) as the line is voiced, then
                                ("done", timings); last marks its final piece
    None                        stop
The mood sets the delivery as in CharacterLab's FC1 server: exaggeration rises with the emotion, and cfg_weight
drops to 0.3 for an emotional line, as Resemble suggests for expressive speech.
"""
import contextlib
import copy
import hashlib
import io
import sys
import tempfile
import time
from multiprocessing.connection import Listener

import librosa
import numpy as np
import torch
import torch.nn.functional as F
from chatterbox.models.s3gen import S3Gen
from chatterbox.models.s3gen.const import S3GEN_SIL
from chatterbox.models.s3gen.s3gen import S3Token2Mel
from chatterbox.models.t3.inference.alignment_stream_analyzer import LLAMA_ALIGNED_HEADS, AlignmentStreamAnalyzer
from chatterbox.mtl_tts import ChatterboxMultilingualTTS, T3Cond, punc_norm
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from transformers import AttentionInterface, StaticCache
from transformers.generation.logits_process import MinPLogitsWarper, RepetitionPenaltyLogitsProcessor, TopPLogitsWarper
from transformers.models.llama.modeling_llama import eager_attention_forward


def longest(text: str, language: str) -> int:
    """Speech tokens (25 a second) a line may take: 1.5 s more than 1.6 times what it should (a voice says about 13
    characters a second in English, 4.5 in Chinese). Chatterbox's own cap is 1000 (40 s), and now and then a line
    goes wrong and babbles on until it gets there, mostly a very short one ("Okay.") or a Chinese one."""
    seconds = len(text) * (0.22 if language in ("zh", "ja", "ko") else 0.075)
    return int(25 * (1.5 + 1.6 * seconds))


SPEECH_TOKENS = 6561    # S3's codebook; the speech model's other ids (start, stop and the like) aren't speech
MEL_HOP = 480           # output samples (24 kHz) per mel frame; a speech token is 2 mel frames, 1/25 s
FRAME = 960             # samples in a video frame (25 fps), and in a speech token
OVERLAP = 8             # mel frames a streamed piece is crossfaded over into the next (CosyVoice's mel_cache_len)
GROWTH = 0.5            # after the first two, a streamed piece is this part of what came before it (fewer joins, and
                        # the next piece still comes before the voice gets to it while the speech model is 1.5x real time)
HOLD = 3 * FRAME        # samples held back from a piece, so its watermark is made with what comes after it too
CONTEXT = 6 * FRAME     # samples of the piece before, watermarked again with the next so it starts as it went on


def kept_attention(module, query, key, value, attention_mask, **kw):
    """Eager attention that keeps its weights on the module, for the layers the babble check reads. The mask comes
    made for SDPA (True = may attend); eager adds it to the scores."""
    if attention_mask is not None and attention_mask.dtype == torch.bool:
        attention_mask = torch.zeros(attention_mask.shape, dtype=query.dtype, device=query.device).masked_fill(
            ~attention_mask, torch.finfo(query.dtype).min)
    out, weights = eager_attention_forward(module, query, key, value, attention_mask, **kw)
    module.weights = weights
    return out, weights


AttentionInterface.register("kept", kept_attention)


class GraphedT3:
    """The speech model's token loop (Chatterbox 0.1.7's T3.inference, MIT), each token's forward pass replayed from
    a CUDA graph over a fixed-size key/value cache. As shipped, the loop ran the 30-layer model op by op from Python
    with eager attention everywhere, about 14 ms a token on an H100, nearly all of it launching kernels; the babble
    check (AlignmentStreamAnalyzer) only reads three heads, so those layers keep eager attention and their weights,
    and the rest use SDPA."""

    def __init__(self, t3, max_len: int = 1024):
        self.t3, self.max_len = t3, max_len
        config = t3.tfmr.config
        config._attn_implementation = "sdpa"
        for layer, _ in LLAMA_ALIGNED_HEADS:
            attention = t3.tfmr.layers[layer].self_attn
            attention.config = copy.copy(config)
            attention.config._attn_implementation = "kept"
        self.cache = StaticCache(config=config, max_cache_len=max_len)
        self.embed = torch.zeros(2, 1, config.hidden_size, device=t3.device, dtype=next(t3.parameters()).dtype)
        self.position = torch.zeros(1, dtype=torch.long, device=t3.device)
        self.graph = None

    def _step(self):
        out = self.t3.tfmr(inputs_embeds=self.embed, past_key_values=self.cache, cache_position=self.position, use_cache=True)
        logits = self.t3.speech_head(out.last_hidden_state)[:, -1]               # (2, vocabulary)
        heads = torch.stack([self.t3.tfmr.layers[l].self_attn.weights[0, h, -1] for l, h in LLAMA_ALIGNED_HEADS])
        return logits, heads                                                    # heads: (3, max_len)

    def _capture(self):
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(2):                  # the cache allocates itself on its first update
                self._step()
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.out = self._step()

    @torch.inference_mode()
    def inference(self, *, t3_cond, text_tokens, max_new_tokens=1000, temperature=0.8, top_p=1.0, min_p=0.05,
                  repetition_penalty=2.0, cfg_weight=0.5, on_token=None, **_):
        """Speech tokens (1, n) for text_tokens (two rows, for classifier-free guidance); on_token(id) after each."""
        t3, hp = self.t3, self.t3.hp
        text_tokens = torch.atleast_2d(text_tokens).to(dtype=torch.long, device=t3.device)
        start = hp.start_speech_token * torch.ones_like(text_tokens[:, :1])
        embeds, len_cond = t3.prepare_input_embeds(t3_cond=t3_cond, text_tokens=text_tokens, speech_tokens=start,
                                                   cfg_weight=cfg_weight)
        bos = torch.tensor([[hp.start_speech_token]], dtype=torch.long, device=t3.device)
        bos_embed = t3.speech_emb(bos) + t3.speech_pos_emb.get_fixed_embedding(0)
        inputs = torch.cat([embeds, torch.cat([bos_embed, bos_embed])], dim=1)
        n0 = inputs.shape[1]
        max_new_tokens = min(max_new_tokens, self.max_len - n0)
        if self.graph is None:
            self._capture()
        # the babble check, fed the three heads' attention rather than through its hooks
        analyzer = AlignmentStreamAnalyzer(t3.tfmr, None, text_tokens_slice=(len_cond, len_cond + text_tokens.size(-1)),
                                           alignment_layer_idx=9, eos_idx=hp.stop_speech_token)
        t3.tfmr.config._attn_implementation = "sdpa"                # it switches the whole model to eager...
        t3.tfmr.config.output_attentions = False
        for layer, _ in LLAMA_ALIGNED_HEADS:
            t3.tfmr.layers[layer].self_attn._forward_hooks.clear()  # ... and spies through hooks
        out = t3.tfmr(inputs_embeds=inputs, past_key_values=self.cache,
                      cache_position=torch.arange(n0, device=t3.device), use_cache=True)
        logits = t3.speech_head(out.last_hidden_state[:, -1])
        heads = [t3.tfmr.layers[l].self_attn.weights[0, h].cpu() for l, h in LLAMA_ALIGNED_HEADS]   # (n0, max_len)

        generated = bos.clone()
        predicted = []
        top_p_warper, min_p_warper = TopPLogitsWarper(top_p=top_p), MinPLogitsWarper(min_p=min_p)
        repetition = RepetitionPenaltyLogitsProcessor(penalty=float(repetition_penalty))
        for i in range(max_new_tokens):
            cond, uncond = logits[0:1], logits[1:2]
            step = cond + cfg_weight * (cond - uncond)
            analyzer.last_aligned_attns = heads
            step = analyzer.step(step, next_token=generated[0, -1].item() if generated.shape[1] else None)
            step = repetition(generated[:1], step)
            if temperature != 1.0:
                step = step / temperature
            step = top_p_warper(generated[:1], min_p_warper(generated[:1], step))
            token = torch.multinomial(torch.softmax(step, dim=-1), num_samples=1)     # (1, 1)
            predicted.append(token)
            generated = torch.cat([generated, token], dim=1)
            if token.view(-1) == hp.stop_speech_token:
                break
            if on_token and int(token) < SPEECH_TOKENS:
                on_token(int(token))
            embed = t3.speech_emb(token) + t3.speech_pos_emb.get_fixed_embedding(i + 1)
            self.embed.copy_(torch.cat([embed, embed]))
            self.position.fill_(n0 + i)
            self.graph.replay()
            logits, rows = self.out
            heads = list(rows.cpu()[:, None])                         # three (1, max_len)
        return torch.cat(predicted, dim=1)


class Voice:
    def __init__(self):
        model = self.model = ChatterboxMultilingualTTS.from_pretrained(device="cuda")
        decode = model.s3gen.inference
        # Chatterbox 0.1.7's multilingual model, patched:
        # - English drops ids outside the codebook before decoding; multilingual doesn't, and when a line goes wrong
        #   such an id crashed the decoder (CUDA "srcIndex < srcSelectDimSize"), after which the GPU context is dead.
        model.s3gen.inference = lambda speech_tokens, **k: decode(speech_tokens=speech_tokens[speech_tokens < SPEECH_TOKENS], **k)
        self.t3 = GraphedT3(model.t3)
        self.conds = {}                             # the conditioning per reference clip, computed once
        # Streamed pieces are decoded by Chatterbox Turbo's distilled decoder (MIT): the same speech tokens to audio,
        # in 2 steps rather than 10 with guidance, about 0.07 s a piece rather than 0.3 on an H100.
        self.decoder = S3Gen(meanflow=True)
        self.decoder.load_state_dict(load_file(hf_hub_download("ResembleAI/chatterbox-turbo", "s3gen_meanflow.safetensors")))
        self.decoder.to("cuda").eval()
        self.decoder_conds = {}
        # the decoders' starting noise, the same for every call while streaming, so the overlap a piece is
        # crossfaded over comes out nearly the same in both calls (CosyVoice fixes it too)
        self.noise = torch.randn(1, 80, 50 * 120, generator=torch.Generator().manual_seed(0)).to("cuda")

    def handle(self, req: dict, send) -> None:
        try:
            if "reference" in req:
                sha = hashlib.sha1(req["reference"]).hexdigest()
                if sha not in self.conds:
                    with tempfile.NamedTemporaryFile(suffix=".wav") as f:
                        f.write(req["reference"])
                        f.flush()
                        self.model.prepare_conditionals(f.name, exaggeration=0.5)
                        wav, _ = librosa.load(f.name, sr=24000)
                    self.conds[sha] = self.model.conds
                    self.decoder_conds[sha] = self.decoder.embed_ref(wav[:self.model.DEC_COND_LEN], 24000, device="cuda")
                self.model.conds, self.decoder_ref = self.conds[sha], self.decoder_conds[sha]
                send(("ok", None))
                return
            language = req.get("language", "en")
            cap = longest(req["text"], language)
            self.model.t3.inference = lambda *a, **k: self.t3.inference(*a, **{**k, "max_new_tokens": cap})
            if req.get("stream"):
                self.stream(req, send)
                return
            with torch.inference_mode():
                wav = self.model.generate(req["text"], language_id=language,
                                          exaggeration=req.get("exaggeration", 0.5), cfg_weight=req.get("cfg", 0.5))
            pcm = (np.clip(wav[0].float().cpu().numpy(), -1, 1) * 32767).astype("<i2")
            send((pcm.tobytes(), self.model.sr))
        except Exception as e:                      # one bad line shouldn't take the voice down...
            send(("error", repr(e)))
            if "CUDA error" in str(e):              # ... but after a CUDA error this process can't use the GPU
                sys.exit(1)                         # again; the container starts a new one

    @torch.inference_mode()
    def stream(self, req: dict, send) -> None:
        """Voices a line in pieces while its speech tokens are still coming, the way CosyVoice 2 streams with this
        decoder's cousin. Every `every` tokens (`first` for the first piece, so the voice starts sooner) the decoder
        runs on all the tokens so far, as its encoder sees the whole line, and only the audio not sent yet is sent.
        Each piece's last OVERLAP mel frames are held back and crossfaded into the start of the next, which decodes
        them again; pieces are whole video frames long, so on the video's timeline they follow on without a gap.
        Pieces after the second grow (GROWTH), so a long line has fewer joins.
        The watermark (Perth, as Chatterbox puts on all it says) is made over each piece with CONTEXT samples before
        it and HOLD after it: made over each piece alone, it started and stopped at every join, which was heard
        about once a second ("watermark": "piece", for comparison; "off" for tests only).
        Sends ("piece", PCM bytes, rate, final) per piece, then ("done", {timings})."""
        model, dec = self.model, self.decoder
        first, every = req.get("first", 20), req.get("every", 25)
        growth, marking = req.get("growth", GROWTH), req.get("watermark", "context")
        t0 = time.time()
        conds = model.conds
        exaggeration = req.get("exaggeration", 0.5)
        if float(exaggeration) != float(conds.t3.emotion_adv[0, 0, 0].item()):
            conds.t3 = T3Cond(speaker_emb=conds.t3.speaker_emb, cond_prompt_speech_tokens=conds.t3.cond_prompt_speech_tokens,
                              emotion_adv=exaggeration * torch.ones(1, 1, 1)).to(device=model.device)
        text = model.tokenizer.text_to_tokens(punc_norm(req["text"]), language_id=req.get("language", "en").lower())
        text = torch.cat([text, text]).to(model.device)     # two rows, for classifier-free guidance
        text = F.pad(F.pad(text, (1, 0), value=model.t3.hp.start_text_token), (0, 1), value=model.t3.hp.stop_text_token)

        tokens: list[int] = []
        state = {"mel": 0, "cache": None, "rest": np.zeros(0, np.float32), "decoded": 0, "before": np.zeros(0, np.float32)}
        n = OVERLAP * MEL_HOP
        window = torch.hamming_window(2 * n, periodic=False, device=model.device)
        lookahead = dec.flow.pre_lookahead_len * dec.flow.token_mel_ratio
        timings = {"pieces": []}

        def decode(final: bool):
            t = time.time()
            # the decoder's own last 3 tokens' frames change once the tokens after them come; finalize=False would
            # leave them out, but in 0.1.7 it trims the encoding and not its mask, and fails, and the decoder is
            # causal, so decoding them and dropping them here comes to the same. At the end, 3 tokens of silence,
            # as Turbo does, so the line's last sound isn't cut.
            line = tokens + [S3GEN_SIL] * 3 if final else tokens
            with self.fixed_noise(), contextlib.redirect_stdout(io.StringIO()):    # it prints on every call
                mel = S3Token2Mel.forward(dec, torch.tensor([line], device=model.device), ref_wav=None, ref_sr=None,
                                          ref_dict=self.decoder_ref, n_cfm_timesteps=2, finalize=True,
                                          noised_mels=self.noise[:, :, :2 * len(line)]).to(dec.dtype)
            if not final:
                mel = mel[:, :, :-lookahead]
            cache = state["cache"]
            feat = mel if cache is None else torch.cat([cache["mel"], mel[:, :, state["mel"]:]], dim=2)
            state["mel"] = mel.shape[2]
            wav, source = dec.hift_inference(feat, None if cache is None else cache["source"])
            wav = wav[0]
            if cache is None:
                wav[:len(dec.trim_fade)] *= dec.trim_fade           # as generate does: spillover from the reference
            else:
                wav[:n] = wav[:n] * window[:n] + cache["speech"] * window[n:]
            if not final:
                state["cache"] = {"mel": feat[:, :, -OVERLAP:], "source": source[:, :, -n:], "speech": wav[-n:]}
                wav = wav[:-n]
            out = np.concatenate([state["rest"], wav.float().cpu().numpy()])
            keep = max(0, len(out) - (HOLD if marking == "context" else 0)) // FRAME * FRAME
            if final:
                out = np.pad(out, (0, -len(out) % FRAME))
                keep = len(out)
            piece, state["rest"] = out[:keep], out[keep:]
            state["decoded"] = len(tokens)
            if not len(piece):
                return
            tw = time.time()
            if marking == "context":      # out's held-back rest is the context after it
                before = state["before"]
                marked = model.watermarker.apply_watermark(np.concatenate([before, out]), sample_rate=model.sr)
                state["before"] = np.concatenate([before, piece])[-CONTEXT:]
                piece = np.asarray(marked[len(before):len(before) + keep], np.float32)
            elif marking == "piece":
                piece = model.watermarker.apply_watermark(piece, sample_rate=model.sr)
            pcm = (np.clip(piece, -1, 1) * 32767).astype("<i2")
            timings["pieces"].append({"at_s": round(time.time() - t0, 3), "tokens": len(tokens),
                                      "audio_s": round(len(pcm) / model.sr, 3), "decode_s": round(tw - t, 3),
                                      "watermark_s": round(time.time() - tw, 3)})
            send(("piece", pcm.tobytes(), model.sr, final))

        def seen(token: int):
            tokens.append(token)
            done = state["decoded"]
            due = first if not done else every if done <= first + every else max(every, int(growth * done))
            if len(tokens) - state["decoded"] >= due:
                decode(False)

        model.t3.inference(t3_cond=conds.t3, text_tokens=text, max_new_tokens=1000, temperature=0.8,
                           cfg_weight=req.get("cfg", 0.5), repetition_penalty=2.0, min_p=0.05, top_p=1.0, on_token=seen)
        timings["tokens"] = len(tokens)
        if tokens:
            decode(True)
        timings["total_s"] = round(time.time() - t0, 3)
        send(("done", timings))

    @contextlib.contextmanager
    def fixed_noise(self):
        real = torch.randn_like
        torch.randn_like = lambda x, **k: self.noise[:, :, :x.shape[-1]].expand(x.shape[0], -1, -1).to(x.dtype).clone()
        try:
            yield
        finally:
            torch.randn_like = real


def main(port: int, key: bytes):
    voice = Voice()
    with Listener(("127.0.0.1", port), authkey=key) as listener:
        print("voice worker ready", flush=True)
        with listener.accept() as conn:
            while (req := conn.recv()) is not None:
                voice.handle(req, conn.send)


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2].encode())
