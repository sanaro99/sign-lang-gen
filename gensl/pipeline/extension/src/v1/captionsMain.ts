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

const tracks=new Map<string,CaptionTrack>();      // by video id; the newest response wins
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
 const t:CaptionTrack={kind:u.searchParams.get('kind')==='asr'?'asr':'manual',lang:(u.searchParams.get('lang')??'').slice(0,20),cues};
 // A translated track ("tlang") is not the speech: keep it only if nothing better came.
 if(u.searchParams.get('tlang')&&tracks.has(id))return;
 tracks.set(id,t);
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
   try{keep(u,this.responseType===''||this.responseType==='text'?this.responseText:typeof this.response==='string'?this.response:'');}catch{/* ignore */}
  });
  return (sendX as (...a:unknown[])=>void).apply(this,a);
 } as typeof XMLHttpRequest.prototype.send;
}

/** Asks the player to load a caption track for the current video: the speaker's language when it is listed
 *  as speech recognition, else an English track, else the first. Captions show on screen as a result. */
function loadTrack(p:Player):boolean{
 const list=p.getPlayerResponse?.()?.captions?.playerCaptionsTracklistRenderer?.captionTracks??[];
 if(list.length===0)return false;
 const pick=list.find(t=>t.kind!=='asr'&&t.languageCode?.startsWith('en'))??list.find(t=>t.languageCode?.startsWith('en'))
  ??list.find(t=>t.kind==='asr')??list[0]!;
 try{
  p.loadModule?.('captions');
  p.setOption?.('captions','track',{languageCode:pick.languageCode,...(pick.kind?{kind:pick.kind}:{})});
  return true;
 }catch{return false;}
}

function request(videoId:string,timeoutMs:number){
 const reply=(r:CaptionReply)=>window.postMessage(r,location.origin);
 const have=tracks.get(videoId);
 if(have){reply({source:MSG,type:'captions',videoId,track:have});return;}
 const p=document.getElementById('movie_player') as Player|null;
 if(!p||p.getVideoData?.()?.video_id!==videoId){reply({source:MSG,type:'captions',videoId,track:null,reason:'no_player'});return;}
 if(!loadTrack(p)){reply({source:MSG,type:'captions',videoId,track:null,reason:'no_captions'});return;}
 let settled=false;
 const done=(t:CaptionTrack|null)=>{if(settled)return;settled=true;reply({source:MSG,type:'captions',videoId,track:t,...(t?{}:{reason:'timeout'})});};
 waiting.set(videoId,[...(waiting.get(videoId)??[]),done]);
 setTimeout(()=>done(null),timeoutMs);
}

if(!window.__genslCaptions){
 window.__genslCaptions=true;
 patch();
 window.addEventListener('message',e=>{
  if(e.source!==window)return;
  const d=e.data as {source?:unknown;type?:unknown;videoId?:unknown;timeoutMs?:unknown}|null;
  if(!d||d.source!==MSG||d.type!=='request'||typeof d.videoId!=='string'||!/^[A-Za-z0-9_-]{11}$/.test(d.videoId))return;
  request(d.videoId,typeof d.timeoutMs==='number'?Math.min(Math.max(d.timeoutMs,1000),20000):8000);
 });
}
