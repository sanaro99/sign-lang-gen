/**
 * Captions between the page (captionsMain.ts, which reads the player's caption track) and the content script,
 * and their shape for the service (/v1/prepare `captions`, service voice/captions.py).
 */
export const MSG='gensl-captions';
export const MAX_CUES=40_000;
const MAX_WORDS=100;

export interface CaptionCue{startMs:number;endMs:number;text?:string;words?:[number,string][]}
export interface CaptionTrack{kind:'asr'|'manual';lang:string;cues:CaptionCue[]}
export interface CaptionReply{source:typeof MSG;type:'captions';videoId:string;track:CaptionTrack|null;reason?:string}

const finite=(v:unknown):v is number=>typeof v==='number'&&Number.isFinite(v)&&v>=0;

/**
 * YouTube's json3 caption format to cues. Speech-recognition tracks time every word ("tOffsetMs" in "segs");
 * uploaded tracks give one time per line. Line breaks and empty segments are dropped.
 */
export function cuesFromJson3(json:unknown):CaptionCue[]{
 const events=(json as {events?:unknown})?.events;
 if(!Array.isArray(events))return [];
 const out:CaptionCue[]=[];
 for(const e of events as Record<string,unknown>[]){
  if(out.length>=MAX_CUES)break;
  const segs=e?.['segs'];
  const start=e?.['tStartMs'],dur=e?.['dDurationMs'];
  if(!Array.isArray(segs)||!finite(start))continue;
  const parts=(segs as Record<string,unknown>[])
   .map(s=>({off:finite(s?.['tOffsetMs'])?s['tOffsetMs'] as number:null,text:typeof s?.['utf8']==='string'?(s['utf8'] as string).replace(/\s+/g,' ').trim():''}))
   .filter(s=>s.text);
  if(parts.length===0)continue;
  const end=start+(finite(dur)?dur:0);
  const timed=parts.length>1&&parts.slice(1).every(s=>s.off!==null);
  if(timed&&parts.length<=MAX_WORDS)out.push({startMs:start,endMs:end,words:parts.map(s=>[s.off??0,s.text.slice(0,100)] as [number,string])});
  else out.push({startMs:start,endMs:end,text:parts.map(s=>s.text).join(' ').slice(0,600)});
 }
 return out;
}

/** Checks a caption track from the page before it is sent on; null when it is not the expected shape. */
export function validTrack(raw:unknown):CaptionTrack|null{
 const t=raw as Partial<CaptionTrack>|null;
 if(!t||typeof t!=='object'||(t.kind!=='asr'&&t.kind!=='manual')||typeof t.lang!=='string'||t.lang.length>20)return null;
 if(!Array.isArray(t.cues)||t.cues.length===0||t.cues.length>MAX_CUES)return null;
 const cues:CaptionCue[]=[];
 for(const c of t.cues as unknown as Record<string,unknown>[]){
  if(!c||typeof c!=='object'||!finite(c['startMs'])||!finite(c['endMs'])||(c['endMs'] as number)<(c['startMs'] as number))return null;
  const cue:CaptionCue={startMs:c['startMs'] as number,endMs:c['endMs'] as number};
  if(c['text']!==undefined){if(typeof c['text']!=='string'||c['text'].length>600)return null;cue.text=c['text'];}
  if(c['words']!==undefined){
   const w=c['words'];
   if(!Array.isArray(w)||w.length>MAX_WORDS)return null;
   for(const p of w)if(!Array.isArray(p)||p.length!==2||!finite(p[0])||typeof p[1]!=='string'||p[1].length>100)return null;
   cue.words=w as [number,string][];
  }
  if(cue.text===undefined&&cue.words===undefined)return null;
  cues.push(cue);
 }
 return {kind:t.kind,lang:t.lang,cues};
}

/** Asks the page for this video's captions. Resolves null when there are none or the page does not answer. */
export function captionsFor(videoId:string,timeoutMs=8000):Promise<CaptionTrack|null>{
 return new Promise(resolve=>{
  let done=false;
  const finish=(t:CaptionTrack|null)=>{if(done)return;done=true;window.removeEventListener('message',on);resolve(t);};
  const on=(e:MessageEvent)=>{
   if(e.source!==window)return;
   const d=e.data as Partial<CaptionReply>|null;
   if(!d||d.source!==MSG||d.type!=='captions'||d.videoId!==videoId)return;
   finish(d.track?validTrack(d.track):null);
  };
  window.addEventListener('message',on);
  window.postMessage({source:MSG,type:'request',videoId,timeoutMs},location.origin);
  setTimeout(()=>finish(null),timeoutMs+1000);
 });
}
