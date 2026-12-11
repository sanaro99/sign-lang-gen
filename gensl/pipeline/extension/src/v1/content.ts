/**
 * Content script for the audio-driven ASL avatar (spec asl-interpreter-avatar, Phase 3).
 *
 * Flow: Enable -> consent (trusted click) -> capture the video's audio -> service worker ->
 * Local_Service -> plans polled back -> each sentence signed by the Bruce avatar as soon as it is
 * ready, one at a time (consecutive interpreting, decision D3). With "Keep rehearsal results" on and
 * cached plans for this video, plans are instead played at their speech times.
 */
import { classifyPage } from '../core/page';
import { sha256Hex } from '../core/consent';
import { focusPlayer, player, video as findVideo } from '../content/youtubeDom';
import { AudioCapture } from './audioCapture';
import { AvatarFrame } from './avatarFrame';
import { motionGaps, toAvatarItem, unknownSigns } from './avatarItem';
import { Overlay } from './overlay';
import type { AudioChunk, ServicePlan, V1Reply, V1Request } from './protocol';
import { RehearsalTimeline, SignQueue } from './signQueue';
import { load, save, type V1Settings } from './settings';

const POLL_MS=400;
type Mode='off'|'consent'|'connecting'|'live'|'rehearsal'|'offline'|'no_audio'|'declined';

let settings:V1Settings={enabled:false,showWhy:false,keepRehearsal:false};
let videoId:string|null=null;
let mode:Mode='off';
let streamId:string|null=null;
let lastSeq=0;
let pollTimer:ReturnType<typeof setInterval>|null=null;
let avatar:AvatarFrame|null=null;
let attachedVideo:HTMLVideoElement|null=null;
let timeline:RehearsalTimeline|null=null;
let wasAd=false;
let generation=0;            // bumps on every teardown; late async results from older generations are ignored
const queue=new SignQueue();
let audioChain:Promise<unknown>=Promise.resolve();
let audioPending=0;

const send=(m:V1Request):Promise<V1Reply>=>chrome.runtime.sendMessage(m).catch(()=>({ok:false,failure:'service_unreachable'} as V1Reply));

const capture=new AudioCapture({
 chunk:c=>sendAudio(c),
 silent:()=>{if(mode==='live')setStatus('No audio heard. If this video is protected, its audio cannot be read.',true);},
 heard:()=>{if(mode==='live')setStatus('Listening');},
 error:reason=>{mode='no_audio';setStatus(reason==='capture_unsupported'?'This browser cannot read video audio.':'Signing unavailable for this video: audio cannot be read',true);},
});
capture.gate=()=>{
 const v=attachedVideo;
 return mode==='live'&&!!streamId&&!!v&&!v.paused&&!v.seeking&&!adPlaying();
};

const overlay=new Overlay({
 enableToggled:()=>void setEnabled(!settings.enabled),
 off:()=>void setEnabled(false),
 allow:fp=>void decide(fp,'accepted'),
 decline:fp=>void decide(fp,'declined'),
 withdraw:()=>void withdraw(),
 review:()=>void askConsent(),
 retry:()=>void begin(),
 keepRehearsal:on=>{void save({keepRehearsal:on}).then(s=>{settings=s;});},
 showWhy:on=>{void save({showWhy:on}).then(s=>{settings=s;});},
 geometry:r=>{overlay.place(r,layout());if(overlay.rect)void save({geometry:overlay.rect}).then(s=>{settings=s;});},
 focusPlayer:()=>focusPlayer(),
});

function adPlaying(){return player()?.classList.contains('ad-showing')??false;}
function layout(){
 const p=player(),rect=(e:Element|null|undefined)=>{if(!e)return null;const r=e.getBoundingClientRect();return r.width>0&&r.height>0?{x:r.x,y:r.y,width:r.width,height:r.height}:null;};
 return {player:rect(p),controls:rect(p?.querySelector('.ytp-chrome-bottom')),captions:rect(p?.querySelector('.caption-window-container'))};
}
function setStatus(text:string,warn=false,retry=false){overlay.status(text,{warn,retry});}

// ---------------------------------------------------------------- audio out
function sendAudio(c:AudioChunk){
 if(!streamId)return;
 if(audioPending>8)return;                     // the service is not keeping up; drop rather than queue audio
 const id=streamId,gen=generation;
 audioPending++;
 audioChain=audioChain.then(async()=>{
  if(gen!==generation||id!==streamId)return;
  const r=await send({kind:'v1.audio',streamId:id,chunk:c});
  if(!r.ok&&gen===generation)onServiceFailure(r.failure);
 }).finally(()=>{audioPending--;});
}
function onServiceFailure(failure:string){
 if(failure==='consent_blocked'){void stopAll();mode='consent';setStatus('Audio consent is needed again.',true);void askConsent();return;}
 if(failure==='service_unreachable'){mode='offline';setStatus('Local service not running. Start it with Start-Local.cmd, then retry.',true,true);void closeStream();}
}

// ---------------------------------------------------------------- plans in
async function poll(){
 if(!streamId||mode!=='live')return;
 const id=streamId,gen=generation;
 const r=await send({kind:'v1.plans',streamId:id,after:lastSeq});
 if(gen!==generation||id!==streamId)return;
 if(!r.ok){onServiceFailure(r.failure);return;}
 if(!('plans' in r))return;
 for(const p of r.plans){lastSeq=Math.max(lastSeq,p.seq);queue.offer(p);}
 pump();
 if(r.status&&!queue.isBusy&&queue.waitingCount===0&&mode==='live'){
  const playing=attachedVideo&&!attachedVideo.paused;
  setStatus(r.status.pending>0?'Listening · translating…':playing?'Listening':'Waiting for the video to play');
 }
}
function pump(){
 if(!avatar?.ready||mode!=='live')return;
 const next=queue.next();
 if(!next)return;
 void sign(next.plan,next.moreQueued||queue.waitingCount>0).finally(()=>{queue.done();pump();});
}
async function sign(plan:ServicePlan,moreQueued:boolean){
 if(!avatar)return;
 if(plan.motion&&avatar.motion){            // recorded motion with per-sign timing and the face track (Phase 4)
  overlay.explain(plan,motionGaps(plan.motion));
  setStatus(queue.waitingCount>0?'Signing · catching up':'Signing');
  // rest:false: between sentences the hands wait in signing space; the avatar goes to rest by itself after a pause
  try{await avatar.playMotion(plan.motion,{rest:false});}catch{}
  return;
 }
 const item=toAvatarItem(plan,{moreQueued});
 if(!item)return;
 const unknown=unknownSigns(item,avatar.signs);
 overlay.explain(plan,unknown);
 setStatus(queue.waitingCount>0?'Signing · catching up':'Signing');
 try{await avatar.play(item);}catch{}
}

// ---------------------------------------------------------------- rehearsal
function rehearsalTick(){
 if(mode!=='rehearsal'||!timeline||!attachedVideo||!avatar?.ready)return;
 const {due}=timeline.due(attachedVideo.currentTime*1000);
 for(const p of due){
  if(p.motion&&avatar.motion){
   overlay.explain(p,motionGaps(p.motion));
   setStatus('Rehearsal: signing aligned with speech');
   void avatar.playMotion(p.motion,{rest:false}).catch(()=>{});
   continue;
  }
  const item=toAvatarItem(p,{moreQueued:false});
  if(!item)continue;
  item.duration=Math.max(0.8,(p.videoEndMs-p.videoStartMs)/1000);
  overlay.explain(p,unknownSigns(item,avatar.signs));
  setStatus('Rehearsal: signing aligned with speech');
  void avatar.play(item).catch(()=>{});      // a newer item interrupts an older one, keeping step with the video
 }
}

// ---------------------------------------------------------------- lifecycle
async function videoKey(id:string){return (await sha256Hex('slg-video:'+id)).slice(0,32);}

async function begin(){
 const v=findVideo();
 if(!videoId||!v){setStatus('Waiting for the video player…');return;}
 const gen=++generation;
 attach(v);
 mode='connecting';setStatus('Connecting to the local service…');
 const key=await videoKey(videoId);
 if(settings.keepRehearsal){
  const r=await send({kind:'v1.rehearsal',videoKey:key,fromMs:0,toMs:24*3600_000});
  if(gen!==generation)return;
  if(r.ok&&'plans' in r&&r.plans.length>0){
   timeline=new RehearsalTimeline(r.plans);timeline.seek(v.currentTime*1000);
   mode='rehearsal';setStatus(`Rehearsal: ${r.plans.length} saved sentences, signed in sync with speech`);
   return;
  }
  if(!r.ok&&r.failure!=='service_error'){onServiceFailure(r.failure);return;}
 }
 const r=await send({kind:'v1.open',videoKey:key,keepRehearsal:settings.keepRehearsal});
 if(gen!==generation){if(r.ok&&'streamId' in r)void send({kind:'v1.close',streamId:r.streamId});return;}
 if(!r.ok||!('streamId' in r)){onServiceFailure(r.ok?'malformed':r.failure);if(mode==='connecting'){mode='offline';setStatus('Could not start signing. Retry?',true,true);}return;}
 streamId=r.streamId;lastSeq=0;queue.clear();queue.resetSeen();
 mode='live';
 await capture.start(v);
 if(gen!==generation)return;
 pollTimer=setInterval(()=>void poll(),POLL_MS);
 setStatus(v.paused?'Waiting for the video to play':'Listening');
}

async function closeStream(){
 if(pollTimer)clearInterval(pollTimer);pollTimer=null;
 const id=streamId;streamId=null;
 if(id)await send({kind:'v1.close',streamId:id});
}
async function stopAll(){
 generation++;
 capture.stop();
 await closeStream();
 queue.clear();timeline=null;
 void avatar?.stop();
}

function attach(v:HTMLVideoElement){
 if(attachedVideo===v)return;
 detach();
 attachedVideo=v;
 for(const [name,fn] of handlers)v.addEventListener(name,fn);
}
function detach(){
 if(attachedVideo)for(const [name,fn] of handlers)attachedVideo.removeEventListener(name,fn);
 attachedVideo=null;
}
const handlers:[string,()=>void][]=[
 ['play',()=>{void capture.resume();void avatar?.speed(1);if(mode==='live')setStatus('Listening');}],
 // The end of the video also fires 'pause'; the last sentences are still signed (consecutive interpreting).
 ['pause',()=>{if(attachedVideo?.ended)return;void avatar?.speed(0);if(mode==='live')setStatus('Paused');}],
 ['seeking',()=>{
  capture.flush();
  const t=(attachedVideo?.currentTime??0)*1000;
  queue.clear();void avatar?.stop();
  if(mode==='live'&&streamId)void send({kind:'v1.reset',streamId,videoTimeMs:t});
  if(mode==='rehearsal')timeline?.seek(t);
 }],
];

async function mountOverlay(){
 if(overlay.host)return;
 avatar=new AvatarFrame();
 avatar.onReady=()=>{pump();rehearsalTick();};
 overlay.mount(avatar.iframe,{showWhy:settings.showWhy,keepRehearsal:settings.keepRehearsal});
 overlay.place(settings.geometry??null,layout());
 setStatus('Loading the signing avatar…');
}
function unmountOverlay(){
 avatar?.dispose();avatar=null;
 overlay.unmount();
}

async function askConsent(){
 const r=await send({kind:'v1.disclosure'});
 if(!r.ok||!('disclosure' in r)){mode='offline';setStatus('Local service not running. Start it with Start-Local.cmd, then retry.',true,true);return;}
 if(settings.consent?.decision==='accepted'&&settings.consent.fingerprint===r.disclosure.fingerprint&&mode!=='consent'){overlay.hideConsent();return;}
 mode='consent';setStatus('Waiting for your consent to process this video’s audio');
 overlay.showConsent(r.disclosure);
}

async function decide(fingerprint:string,decision:'accepted'|'declined'){
 settings=await save({consent:{fingerprint,decision}});
 overlay.hideConsent();
 if(decision==='declined'){mode='declined';await stopAll();setStatus('Audio processing declined. Choose Settings to review.');return;}
 await begin();          // still inside the trusted click, so the AudioContext may start
}
async function withdraw(){
 await stopAll();
 settings=await save({consent:{fingerprint:settings.consent?.fingerprint??'0'.repeat(64),decision:'declined'}});
 mode='declined';setStatus('Audio consent withdrawn. Nothing is being processed.');
}

async function setEnabled(on:boolean){
 settings=await save({enabled:on});
 overlay.mountToggle(on);
 if(on)await activate();else{await stopAll();unmountOverlay();mode='off';}
}

async function activate(){
 if(!settings.enabled||!videoId)return;
 await mountOverlay();
 const r=await send({kind:'v1.disclosure'});
 if(!r.ok||!('disclosure' in r)){mode='offline';setStatus('Local service not running. Start it with Start-Local.cmd, then retry.',true,true);return;}
 const c=settings.consent;
 if(c?.decision==='accepted'&&c.fingerprint===r.disclosure.fingerprint)await begin();
 else if(c?.decision==='declined'&&c.fingerprint===r.disclosure.fingerprint){mode='declined';setStatus('Audio processing declined. Choose Settings to review.');}
 else{mode='consent';setStatus('Waiting for your consent to process this video’s audio');overlay.showConsent(r.disclosure);}
}

async function onPage(){
 const page=classifyPage(location.href);
 const id=page.kind==='watch'?page.videoId:null;
 if(id===videoId)return;
 await stopAll();detach();
 videoId=id;
 if(!id){unmountOverlay();overlay.unmountToggle();mode='off';return;}
 overlay.mountToggle(settings.enabled);
 if(settings.enabled)await activate();
}

function watchAds(){
 const ad=adPlaying();
 if(ad!==wasAd){
  wasAd=ad;capture.flush();
  if(!ad&&mode==='live'&&streamId&&attachedVideo)void send({kind:'v1.reset',streamId,videoTimeMs:attachedVideo.currentTime*1000});
  if(mode==='live')setStatus(ad?'Paused during the advertisement':'Listening');
 }
 // YouTube may replace the <video> element; follow it.
 const v=findVideo();
 if(v&&attachedVideo&&v!==attachedVideo&&mode==='live'){void stopAll().then(()=>begin());}
 rehearsalTick();
}

async function boot(){
 settings=await load();
 await onPage();
 for(const name of ['yt-navigate-finish','popstate'])window.addEventListener(name,()=>void onPage());
 setInterval(()=>{void onPage();watchAds();if(overlay.host)overlay.place(overlay.rect??settings.geometry??null,layout());},250);
 document.addEventListener('fullscreenchange',()=>{overlay.fullscreen();overlay.place(overlay.rect,layout());});
 chrome.storage.onChanged.addListener((changes,area)=>{
  if(area!=='local'||!changes['slgV1'])return;
  void load().then(s=>{
   const was=settings.consent;settings=s;
   if(was?.decision==='accepted'&&(s.consent?.decision!=='accepted'||s.consent.fingerprint!==was.fingerprint)&&(mode==='live'||mode==='rehearsal')){
    void stopAll().then(()=>{mode='declined';setStatus('Audio consent changed in another tab. Nothing is being processed.');});
   }
  });
 });
 window.addEventListener('pagehide',()=>{void stopAll();});
}
void boot();
