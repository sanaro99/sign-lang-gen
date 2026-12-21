/**
 * Runs in the YouTube page itself (manifest "world": "MAIN", document_start), not in the extension.
 *
 * Reads the caption track that YouTube's own player loads, so the service can translate the whole video
 * ahead of time without downloading anything (service voice/captions.py). YouTube answers a direct caption
 * request with nothing unless it carries the player's own session token, so this script does not fetch
 * captions itself: it keeps a copy of the player's caption responses, and when the extension asks for a
 * video's captions and none were loaded yet, it asks the player to turn captions on (which loads them).
 *
 * Talks to the extension's content script with window messages only. Nothing here can reach the extension's
 * own APIs, and the content script checks what it receives (captionsBridge.ts), as does the service.
 */
import { cuesFromJson3, MSG, type CaptionReply, type CaptionTrack } from './captionsBridge';

declare global { interface Window { __genslCaptions?: boolean } }

interface Player extends HTMLElement {
 getVideoData?():{video_id?:string};
 getPlayerResponse?():{captions?:{playerCaptionsTracklistRenderer?:{captionTracks?:{languageCode?:string;kind?:string;vssId?:string}[]}}};
 loadModule?(name:string):void;
 setOption?(module:string,option:string,value:unknown):void;
}

const tracks=new Map<string,CaptionTrack>();      // by video id; an English track wins over any other
const english=(lang:string)=>/^en\b/i.test(lang);
const waiting=new Map<string,((t:CaptionTrack|null)=>void)[]>();

function keep(url:string,text:string){
 if(!url.includes('/api/timedtext'))return;
 let u:URL;
 try{u=new URL(url,location.href);}catch{return;}
 const id=u.searchParams.get('v');
 if(!id||!text)return;
 let json:unknown;
 try{json=JSON.parse(text);}catch{return;}            // only the json3 format is read
 const cues=cuesFromJson3(json);
 if(cues.length===0)return;
 // A translated track ("tlang") is in the language it was translated to, not the speaker's.
 const lang=(u.searchParams.get('tlang')||u.searchParams.get('lang')||'').slice(0,20);
 const t:CaptionTrack={kind:u.searchParams.get('kind')==='asr'?'asr':'manual',lang,cues};
 const had=tracks.get(id);
 if(had&&english(had.lang)&&!english(lang))return;    // the service translates English: keep the English one
 tracks.set(id,t);
 if(!english(lang))return;                             // a request waits for English
 for(const done of waiting.get(id)??[])done(t);
 waiting.delete(id);
}

function patch(){
 const origFetch=window.fetch;
 window.fetch=async function(this:unknown,...args:Parameters<typeof fetch>){
  const r=await origFetch.apply(this,args);
  try{
   const u=args[0] instanceof Request?args[0].url:String(args[0]);
   if(u.includes('/api/timedtext'))void r.clone().text().then(t=>keep(u,t),()=>{});
  }catch{/* never disturb the page */}
  return r;
 };
 const open=XMLHttpRequest.prototype.open;
 const sendX=XMLHttpRequest.prototype.send;
 XMLHttpRequest.prototype.open=function(this:XMLHttpRequest&{__gensl?:string},method:string,url:string|URL,...rest:unknown[]){
  this.__gensl=String(url);
  return (open as (...a:unknown[])=>void).call(this,method,url,...rest);
 } as typeof XMLHttpRequest.prototype.open;
 XMLHttpRequest.prototype.send=function(this:XMLHttpRequest&{__gensl?:string},...a:unknown[]){
  const u=this.__gensl??'';
  if(u.includes('/api/timedtext'))this.addEventListener('load',()=>{
   try{
    const r=this.responseType===''||this.responseType==='text'?this.responseText
     :this.responseType==='json'&&this.response?JSON.stringify(this.response):typeof this.response==='string'?this.response:'';
    keep(u,r);
   }catch{/* ignore */}
  });
  return (sendX as (...a:unknown[])=>void).apply(this,a);
 } as typeof XMLHttpRequest.prototype.send;
}

/** Asks the player to load the video's English captions (uploaded ones before automatic ones, which the player
 *  does by itself). They show on screen as a result. False when the video has no English captions. */
function loadTrack(p:Player):boolean{
 const list=p.getPlayerResponse?.()?.captions?.playerCaptionsTracklistRenderer?.captionTracks??[];
 const pick=list.find(t=>english(t.languageCode??''));
 if(!pick)return false;
 try{
  p.loadModule?.('captions');
  p.setOption?.('captions','track',{languageCode:pick.languageCode});
  return true;
 }catch{return false;}
}

/**
 * Answers the extension with this video's captions. While an advertisement plays the player shows another video,
 * and the captions module may not be ready at once, so this keeps trying (asking the player again every 1.5 s)
 * until the track arrives or the time is up.
 */
function request(videoId:string,timeoutMs:number){
 const reply=(track:CaptionTrack|null,reason?:string)=>window.postMessage({source:MSG,type:'captions',videoId,track,...(reason?{reason}:{})} satisfies CaptionReply,location.origin);
 const have=tracks.get(videoId);
 if(have&&english(have.lang)){reply(have);return;}
 const until=Date.now()+timeoutMs;
 let askedAt=0,settled=false;
 const done=(t:CaptionTrack|null,reason?:string)=>{if(settled)return;settled=true;clearInterval(timer);reply(t,reason);};
 waiting.set(videoId,[...(waiting.get(videoId)??[]),t=>done(t)]);
 const step=()=>{
  if(settled)return;
  if(Date.now()>until){done(null,'timeout');return;}
  const p=document.getElementById('movie_player') as Player|null;
  if(!p||p.getVideoData?.()?.video_id!==videoId)return;       // not this video yet (an advertisement, or loading)
  if(Date.now()-askedAt<1500)return;
  askedAt=Date.now();
  if(!loadTrack(p))done(null,'no_captions');
 };
 const timer=setInterval(step,250);
 step();
}

if(!window.__genslCaptions){
 window.__genslCaptions=true;
 patch();
 window.addEventListener('message',e=>{
  if(e.source!==window)return;
  const d=e.data as {source?:unknown;type?:unknown;videoId?:unknown;timeoutMs?:unknown}|null;
  if(!d||d.source!==MSG||d.type!=='request'||typeof d.videoId!=='string'||!/^[A-Za-z0-9_-]{11}$/.test(d.videoId))return;
  request(d.videoId,typeof d.timeoutMs==='number'?Math.min(Math.max(d.timeoutMs,1000),30000):8000);
 });
}
