// The page's language, English or Chinese, from Settings (kept in localStorage; at first, the browser's). It sets
// the page's words, the personas' names and profiles, and the language they answer and listen in. Elements carry
// their text as keys: data-i18n (the text), data-i18n-title (the tooltip and label), data-i18n-ph (the placeholder).
import { pref, setPref } from './prefs.js';

const S = {
  en: {
    chats: 'Chats', contacts: 'Contacts', you: 'You', theme: 'Light or dark', settings: 'Settings', search: 'Search',
    startOver: 'Start this chat over', characters: 'Characters',
    voiceCall: 'Voice call', videoCall: 'Video call', chatInfo: 'Chat info', pane: 'Show or hide their picture',
    connecting: 'Connecting…', speaking: 'Speaking…', typing: 'Typing…', hearing: 'Hearing you…', listening: 'Listening',
    offline: 'Bridge offline', bridgeOffline: 'The bridge is offline: run run.cmd (:8001)',
    restartBridge: 'The bridge is running older code than what is on disk ({f} changed since it started): restart it.',
    missingFiles: 'These files are missing: {f}.',
    standInStarting: 'Their own voice is still starting, so a stand-in voice fills in until it is ready.',
    standInMissing: 'Their voice clip is missing ({f}), so a stand-in voice fills in.',
    standInFailed: 'Their own voice failed ({e}), so a stand-in voice fills in.',
    emoji: 'Emoji', mic: 'Hands-free listening, on this machine', micStop: 'Listening (click to stop)',
    speakUpBtn: 'They speak up on their own when you have been quiet',
    modeBtn: 'Interrupt: a new message cuts off the reply in progress. Queue: replies wait their turn.',
    interrupt: 'Interrupt', queue: 'Queue', listenText: 'Listening — just talk', hint: 'Enter to send · Shift+Enter for a new line',
    send: 'Send', more: 'More', message: 'Message', speakUp: 'Speak up', clearChat: 'Clear chat', profile: 'Profile',
    micOn: 'Mic on', micOff: 'Mic off', hangUp: 'Hang up', stop: 'Stop', speakerOn: 'Speaker', muted: 'Muted',
    hide: 'Hide', voiceCallAt: 'Voice call · {t}', videoCallAt: 'Video call · {t}', callEnded: 'Call ended · {t}',
    calling: 'Calling…', callCancelled: 'Call cancelled',
    videoStarting: 'The video is starting (about a minute when its GPU is cold)…',
    avatarFailed: 'The video did not load: voice only', videoError: 'Video: {e}',
    age: 'Age', region: 'Region', work: 'Occupation', status: "What's up", about: 'About', photos: 'Photos',
    noPhotos: 'No photos yet', back: 'Back', setPhoto: 'Make this their photo',
    setPhotoAsk: 'Make this their photo? Their video calls will use it too.',
    photoSet: 'Photo changed; their next video call uses it', photoNotSet: "The photo wasn't changed: {e}",
    conversation: 'Conversation', handsFree: 'Hands-free mic',
    handsFreeSub: 'Just talk; it is sent when you pause. The audio stays on this machine.',
    speakUpTitle: "Speak up when I'm quiet", speakUpSub: 'After about 25 s, then once more after a minute',
    midReply: 'Sending mid-reply', modeInterrupt: 'Cuts off their reply and answers the new message',
    modeQueue: 'Waits: replies are said in order',
    quality: 'Video quality', qualitySub: 'The Modal GPU is billed while it is up. Balanced leaves it room for the voice; with Best, the voice can fall behind.',
    best: 'Best · H100 · ~$3.95/hr', balanced: 'Balanced · H100 · ~$3.95/hr', fast: 'Fast · L40S · ~$1.95/hr',
    appearance: 'Appearance', themeTitle: 'Theme', auto: 'Auto', light: 'Light', dark: 'Dark', language: 'Language',
    clearHistory: 'Clear chat history', confirmClear: 'Clear your chat history with {name}? They forget this conversation.',
    cancel: 'Cancel', clear: 'Clear', cleared: 'Chat history cleared',
    sayHi: 'Say hi 👋', voicePrefix: '[Voice] ', yesterday: 'Yesterday', noReply: 'No reply: {e}',
    micUnavailable: 'The mic is unavailable ({e})',
  },
  zh: {
    chats: '聊天', contacts: '通讯录', you: '我', theme: '浅色或深色', settings: '设置', search: '搜索',
    startOver: '重新开始这段聊天', characters: '角色',
    voiceCall: '语音通话', videoCall: '视频通话', chatInfo: '聊天信息', pane: '显示或隐藏对方的画面',
    connecting: '连接中…', speaking: '正在说话…', typing: '对方正在输入…', hearing: '正在听你说…', listening: '聆听中',
    offline: '桥接服务离线', bridgeOffline: '桥接服务离线：请运行 run.cmd（:8001）',
    restartBridge: '桥接服务运行的是旧代码（启动后 {f} 已更改）：请重启它。',
    missingFiles: '找不到这些文件：{f}。',
    standInStarting: '对方自己的声音还在启动，准备好之前先用替代声音。',
    standInMissing: '对方的声音样本不见了（{f}），所以先用替代声音。',
    standInFailed: '对方自己的声音出错了（{e}），所以先用替代声音。',
    emoji: '表情', mic: '免提聆听（在本机处理）', micStop: '聆听中（点击停止）',
    speakUpBtn: '你沉默一会儿后，对方会主动说话',
    modeBtn: '打断：新消息会打断正在进行的回复。排队：回复按顺序进行。',
    interrupt: '打断', queue: '排队', listenText: '聆听中 — 直接说话', hint: 'Enter 发送 · Shift+Enter 换行',
    send: '发送', more: '更多', message: '发消息', speakUp: '主动说话', clearChat: '清空聊天', profile: '资料',
    micOn: '麦克风已开', micOff: '麦克风已关', hangUp: '挂断', stop: '停止', speakerOn: '扬声器', muted: '已静音',
    hide: '隐藏', voiceCallAt: '语音通话 · {t}', videoCallAt: '视频通话 · {t}', callEnded: '通话结束 · {t}',
    calling: '正在呼叫…', callCancelled: '已取消通话',
    videoStarting: '视频正在启动（GPU 冷启动约需一分钟）…',
    avatarFailed: '视频没有加载出来：仅语音', videoError: '视频：{e}',
    age: '年龄', region: '地区', work: '职业', status: '个性签名', about: '简介', photos: '相册',
    noPhotos: '还没有照片', back: '返回', setPhoto: '设为 TA 的头像',
    setPhotoAsk: '把这张设为 TA 的头像吗？视频通话也会用这张。',
    photoSet: '头像已更换，下次视频通话会用这张', photoNotSet: '头像没有更换：{e}',
    conversation: '对话', handsFree: '免提麦克风',
    handsFreeSub: '直接说话，你停顿时自动发送。音频只在本机处理。',
    speakUpTitle: '我沉默时对方主动说话', speakUpSub: '约 25 秒后一次，一分钟后再一次',
    midReply: '回复中途发消息', modeInterrupt: '打断对方的回复，回答新消息', modeQueue: '等待：对方按顺序回复',
    quality: '视频画质', qualitySub: 'Modal GPU 开着就计费。“均衡”给声音留出余量；选“最佳”时，声音可能跟不上。',
    best: '最佳 · H100 · 约 $3.95/小时', balanced: '均衡 · H100 · 约 $3.95/小时', fast: '快速 · L40S · 约 $1.95/小时',
    appearance: '外观', themeTitle: '主题', auto: '自动', light: '浅色', dark: '深色', language: '语言',
    clearHistory: '清空聊天记录', confirmClear: '清空与{name}的聊天记录？对方会忘记这段对话。',
    cancel: '取消', clear: '清空', cleared: '聊天记录已清空',
    sayHi: '打个招呼吧 👋', voicePrefix: '[语音] ', yesterday: '昨天', noReply: '没有回复：{e}',
    micUnavailable: '麦克风不可用（{e}）',
  },
};

export const lang = (() => {
  const saved = pref('lang', '');
  if (saved in S) return saved;
  return (navigator.language || '').toLowerCase().startsWith('zh') ? 'zh' : 'en';
})();
export const locale = lang === 'zh' ? 'zh-CN' : 'en-GB';

export function t(key, vars = {}) {
  const s = S[lang][key] ?? S.en[key] ?? key;
  return s.replace(/\{(\w+)\}/g, (_, k) => vars[k] ?? '');
}

// a persona's field in the page's language ({en, zh})
export function pick(o) {
  return o?.[lang] ?? o?.en ?? '';
}

// switching reloads the page, which is written in one language throughout
export function setLang(l) {
  if (l === lang || !(l in S)) return;
  setPref('lang', l);
  location.reload();
}

export function translate(root = document) {
  document.documentElement.lang = locale;
  for (const e of root.querySelectorAll('[data-i18n]')) e.textContent = t(e.dataset.i18n);
  for (const e of root.querySelectorAll('[data-i18n-title]')) {
    e.title = t(e.dataset.i18nTitle);
    e.setAttribute('aria-label', e.title);
  }
  for (const e of root.querySelectorAll('[data-i18n-ph]')) e.placeholder = t(e.dataset.i18nPh);
}
