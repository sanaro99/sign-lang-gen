/**
 * Content script for the audio-driven ASL avatar (spec asl-interpreter-avatar, Phase 3).
 *
 * Flow: ASL button -> consent (trusted click) -> then one of:
 * - **Captions + voice** (first choice): the page's own caption track (captionsMain.ts) is sent to the service,
 *   which translates every sentence into gloss ahead of time, from the viewer's position on. The video's audio
 *   is still captured as it plays: when a sentence has been spoken, its ready gloss is planned with the
 *   speaker's live voice (pace, stress, pauses) and signed about half a second later. Only the parts that need
 *   the voice run live, so the live work is small.
 * - **Prepared** (normal): the local service downloads the video's whole audio once and signs every
 *   sentence in the background, starting at the viewer's position, even while paused. Finished
 *   sentences are played at their speech times, in sync with the video. Playback is never blocked: a
 *   part that is not ready yet is simply not signed, and the button and window show the progress.
 * - **Live** (fallback, when the audio cannot be downloaded): capture the video's audio as it plays,
 *   and sign each sentence as soon as it is ready, one at a time (consecutive interpreting, D3).
 * - **Rehearsal**: with "Keep rehearsal results" on and saved plans for this video, play those.
 */
import { classifyPage } from '../core/page';
import { sha256Hex } from '../core/consent';
import { focusPlayer, player, video as findVideo } from '../content/youtubeDom';
import { AudioCapture } from './audioCapture';
import { captionsFor } from './captionsBridge';
import { AvatarFrame } from './avatarFrame';
import { motionGaps, toAvatarItem, unknownSigns } from './avatarItem';
import { Overlay, type StatusTone } from './overlay';
import { PlayerButton, type Tone } from './playerButton';
import type { AudioChunk, PrepareStatus, ServicePlan, V1Reply, V1Request } from './protocol';
import { CatchUp, PLAY_GRACE_MS, RehearsalTimeline, settleWithin, SignQueue, type Start } from './signQueue';
import { DEFAULTS, load, save, type V1Settings } from './settings';
import { reachServer } from './wake';

const POLL_MS=400;
// What to say when the service does not answer: on this computer the viewer can start it; a hosted server may be
// switched off or busy, which the viewer cannot fix.
const OFFLINE=__SLG_HOSTED__
 ?__SLG_WAKE_URL__?'The GenSL signing server is not answering. Retry to switch it on again.'
  :'The GenSL signing server is not answering right now. It may be switched off or busy; try again later.'
 :'The signing service on this computer is not running. Start it, then retry.';
const PREPARE_POLL_MS=1000;
const GUIDE_KEEP_MS=60_000;   // a finished caption job is still asked about now and then, so the service keeps it
type Mode='off'|'consent'|'waking'|'connecting'|'prepared'|'live'|'rehearsal'|'offline'|'no_audio'|'declined';

let settings:V1Settings={...DEFAULTS};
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
const catchUp=new CatchUp();      // prepared and rehearsal sentences, in step with the video
let contentMs=0;                  // the video's own time, kept while an advertisement plays
let audioChain:Promise<unknown>=Promise.resolve();
let audioPending=0;
let pending=0;                // sentences the service is still translating (from the last poll)
let jobId:string|null=null;   // whole-video preparation job
let jobSeq=0;
let jobTimer:ReturnType<typeof setInterval>|null=null;
let prep:PrepareStatus|null=null;
let captionsAgreed=false;     // the consent the viewer gave covers reading the video's captions
let guided=false;             // the live stream signs glosses made ahead from the captions (jobId is that job)
let noteUntil=0;              // a note that must stay readable for a while (why signing fell back to listening)

const send=(m:V1Request):Promise<V1Reply>=>chrome.runtime.sendMessage(m).catch(()=>({ok:false,failure:'service_unreachable'} as V1Reply));

const capture=new AudioCapture({
 chunk:c=>sendAudio(c),
 silent:()=>{if(mode==='live')setStatus('No audio heard. If this video is protected, its audio cannot be read.','warn');},
 heard:()=>idleStatus(),
 error:reason=>{mode='no_audio';setStatus(reason==='capture_unsupported'?'This browser cannot read video audio.':'Signing unavailable for this video: audio cannot be read','warn');},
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
 retry:()=>void activate(),
 keepRehearsal:on=>{void save({keepRehearsal:on}).then(s=>{settings=s;});},
 showWhy:on=>{void save({showWhy:on}).then(s=>{settings=s;});},
 moved:(anchor,rect)=>{void save(anchor?{anchor}:{anchor:undefined,geometry:rect}).then(s=>{settings=s;});},
 size:size=>{void save({size}).then(s=>{settings=s;});},
 backdrop:backdrop=>{void save({backdrop}).then(s=>{settings=s;});},
 showGloss:on=>{void save({showGloss:on}).then(s=>{settings=s;});},
 view:(v,done)=>{void avatar?.view(v);if(done)void save({view:v}).then(s=>{settings=s;});},
 focusPlayer:()=>focusPlayer(),
});

function adPlaying(){return player()?.classList.contains('ad-showing')??false;}
/** Where the video is, in ms. During an advertisement the <video> element plays the ad, so its time is not the
 * video's: the last time seen before the ad is used instead. */
function videoMs(){
 const v=attachedVideo;
 if(v&&!adPlaying())contentMs=v.currentTime*1000;
 return contentMs;
}
const button=new PlayerButton(()=>void setEnabled(!settings.enabled));
function layout(){
 const p=player(),rect=(e:Element|null|undefined)=>{if(!e)return null;const r=e.getBoundingClientRect();return r.width>0&&r.height>0?{x:r.x,y:r.y,width:r.width,height:r.height}:null;};
 return {player:rect(p),controls:rect(p?.querySelector('.ytp-chrome-bottom'))};
}
const TONE:Record<StatusTone,Tone>={live:'live',busy:'busy',warn:'warn',note:'idle'};
/** Status in the window, the note under the signer, and the dot on the player-bar button. */
function setStatus(text:string,tone:StatusTone='live',retry=false){
 overlay.status(text,{tone,retry});
 button.set(settings.enabled,TONE[tone],text);
}
/** Status while nothing is being signed: translating (the slow part, about 6 s a sentence on a laptop), listening, or waiting. */
function idleStatus(){
 if(mode!=='live'||queue.isBusy||queue.waitingCount>0||Date.now()<noteUntil)return;
 if(pending>0){setStatus(guided?'Fitting the next sentence to the voice…':'Translating what was just said…','busy');return;}
 setStatus((attachedVideo&&!attachedVideo.paused?'Listening':'Waiting for the video to play')+guideNote());
}
/** The player-bar button when YouTube's bar is there, otherwise the floating fallback button. */
function showToggle(){
 if(button.ensure()){overlay.unmountToggle();button.set(settings.enabled);}
 else overlay.mountToggle(settings.enabled);
}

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
 if(failure==='consent_blocked'){void stopAll();mode='consent';setStatus('Audio consent is needed again.','warn');void askConsent();return;}
 if(failure==='service_unreachable'){mode='offline';setStatus(OFFLINE,'warn',true);void closeStream();}
}

// ---------------------------------------------------------------- plans in
async function poll(){
 if(!streamId||mode!=='live')return;
 const id=streamId,gen=generation;
 const r=await send({kind:'v1.plans',streamId:id,after:lastSeq});
 if(gen!==generation||id!==streamId)return;
 if(!r.ok){onServiceFailure(r.failure);return;}
 if(!('plans' in r)||!('status' in r)&&'prepare' in r)return;
 for(const p of r.plans){lastSeq=Math.max(lastSeq,p.seq);queue.offer(p);}
 pump();
 const st='status' in r?r.status:undefined;
 if(st)pending=st.pending;
 if(st&&!queue.isBusy&&queue.waitingCount===0&&mode==='live'){
  idleStatus();
 }
}
function pump(){
 if(!avatar?.ready||mode!=='live')return;
 const next=queue.next();
 if(!next)return;
 void sign(next.plan,next.moreQueued||queue.waitingCount>0).finally(()=>{queue.done();pump();});
}
/** How long after the speaker finished this sentence it starts being signed (null when unknown). */
function lagMs(plan:ServicePlan):number|null{
 const v=attachedVideo;
 if(!v||!Number.isFinite(plan.videoEndMs))return null;
 const lag=v.currentTime*1000-plan.videoEndMs;
 return lag>=0&&lag<120_000?lag:null;
}
function signingStatus(lag:number|null){
 const behind=lag!==null&&lag>=1500?` · ${Math.round(lag/1000)} s behind the speaker`:'';
 setStatus((queue.waitingCount>0?'Signing · catching up':'Signing')+behind);
}
/** Time in which the avatar's signing moves on: the video plays and the tab is visible. */
const signingRuns=()=>!!attachedVideo&&!attachedVideo.paused&&document.visibilityState==='visible';
/** Waits for the avatar to finish a sentence; if it never answers, stops it so the queue moves on. */
async function played(work:Promise<unknown>,plannedMs:number){
 const r=await settleWithin(work,Math.max(0,plannedMs)+PLAY_GRACE_MS,signingRuns);
 if(r===null){console.warn('GenSL: the avatar did not finish a sentence in time; moving on');void avatar?.stop();}
}
async function sign(plan:ServicePlan,moreQueued:boolean){
 if(!avatar)return;
 const lag=lagMs(plan);
 const spokenMs=plan.videoEndMs-plan.videoStartMs;
 overlay.gloss(plan.gloss??null);
 try{
  if(plan.motion&&avatar.motion){            // recorded motion with per-sign timing and the face track (Phase 4)
   overlay.explain(plan,motionGaps(plan.motion),lag);
   signingStatus(lag);
   // rest:false: between sentences the hands wait in signing space; the avatar goes to rest by itself after a pause
   try{await played(avatar.playMotion(plan.motion,{rest:false}),Math.max(plan.motion.durationMs||0,spokenMs||0));}catch{}
   return;
  }
  const item=toAvatarItem(plan,{moreQueued});
  if(!item)return;
  const unknown=unknownSigns(item,avatar.signs);
  overlay.explain(plan,unknown,lag);
  signingStatus(lag);
  try{await played(avatar.play(item),item.duration*1000);}catch{}
 }finally{overlay.gloss(null);}
}

// ---------------------------------------------------------------- rehearsal
function rehearsalTick(){
 if(mode!=='rehearsal'&&mode!=='prepared'||!timeline||!attachedVideo||!avatar?.ready||adPlaying())return;
 const t=videoMs(),next=()=>timeline?.nextStart(t)??null;
 const {due}=timeline.due(t);
 const motion=due.filter(p=>p.motion&&avatar!.motion);
 for(const p of due){
  if(p.motion&&avatar.motion)continue;
  const item=toAvatarItem(p,{moreQueued:false});
  if(!item)continue;
  item.duration=Math.max(0.8,(p.videoEndMs-p.videoStartMs)/1000);
  overlay.explain(p,unknownSigns(item,avatar.signs));
  scheduledStatus();
  catchUp.clear();
  void avatar.play(item).catch(()=>{});      // a newer item interrupts an older one, keeping step with the video
 }
 const s=motion.length?catchUp.due(motion,t,next()):catchUp.tick(t,next());
 if(s)playScheduled(s);
}
function scheduledStatus(){if(mode==='prepared')preparedStatus();else setStatus('Rehearsal: signing aligned with speech');}
/** Signs one prepared sentence; when it ends, the next waiting one starts (see CatchUp). */
function playScheduled(s:Start){
 const a=avatar,gen=generation;
 if(!a||!s.plan.motion)return;
 overlay.explain(s.plan,motionGaps(s.plan.motion),s.lagMs>=1500?s.lagMs:null);
 scheduledStatus();
 overlay.gloss(s.plan.gloss??null);
 void a.playMotion(s.plan.motion,{rest:false,rate:s.rate}).catch(()=>{}).then(()=>{
  if(gen!==generation||a!==avatar)return;
  const t=videoMs(),n=catchUp.finished(s.id,t,timeline?.nextStart(t)??null);
  if(n)playScheduled(n);else if(!catchUp.busy)overlay.gloss(null);
 });
}

// ---------------------------------------------------------------- lifecycle
async function videoKey(id:string){return (await sha256Hex('slg-video:'+id)).slice(0,32);}

async function begin(){
 const v=findVideo();
 if(!videoId||!v){setStatus('Waiting for the video player…','busy');return;}
 const gen=++generation;
 attach(v);
 mode='connecting';setStatus('Connecting to the signing service…','busy');
 const key=await videoKey(videoId);
 if(await startGuided(key,v,gen))return;
 if(gen!==generation)return;
 if(await startPrepared(key,gen))return;
 if(gen!==generation)return;
 await startLive(key,v,gen);
}

/** How far the translation from captions has got, for the status line (empty when not used). */
function guideNote(){
 if(!guided||!prep)return '';
 if(prep.phase==='failed')return ' · captions could not be used, so speech is recognised live';
 if(prep.phase==='complete')return ' · whole video translated from captions';
 return ` · ${Math.round(prepFraction()*100)}% translated from captions`;
}

// ---------------------------------------------------------------- captions + voice
/**
 * Sends the page's captions to the service to translate the whole video ahead of time, and opens a live stream
 * that signs those glosses in time with the speaker's voice. False when there are no captions or the service
 * cannot use them (then the other ways are tried).
 */
async function startGuided(key:string,v:HTMLVideoElement,gen:number):Promise<boolean>{
 if(!captionsAgreed)return false;            // this service does not take captions, so the viewer was not asked
 setStatus('Reading the video’s captions…','busy');
 const track=await captionsFor(videoId!,adPlaying()?30_000:10_000);   // an advertisement plays first: wait for the video
 if(gen!==generation)return true;
 if(!track)return false;
 const r=await send({kind:'v1.prepare',videoKey:key,videoId:videoId!,keepRehearsal:settings.keepRehearsal,fromMs:videoMs(),captions:track});
 if(gen!==generation){if(r.ok&&'jobId' in r)void send({kind:'v1.prepareClose',jobId:r.jobId});return true;}
 if(!r.ok||!('jobId' in r)){
  if(!r.ok&&r.failure!=='service_error'){onServiceFailure(r.failure);return true;}
  return false;
 }
 jobId=r.jobId;jobSeq=0;prep=null;guided=true;
 await startLive(key,v,gen,r.jobId);
 if(gen!==generation)return true;
 if(mode!=='live'){await closeJob();return true;}      // saved rehearsal plans, or the stream did not open
 jobTimer=setInterval(()=>void pollGuide(),PREPARE_POLL_MS);
 void pollGuide();
 return true;
}
let guideAskedAt=0;
async function pollGuide(){
 if(mode!=='live'||!guided||!jobId)return;
 const done=prep?.phase==='complete'||prep?.phase==='failed';
 if(done&&Date.now()-guideAskedAt<GUIDE_KEEP_MS)return;
 guideAskedAt=Date.now();
 const id=jobId,gen=generation;
 const r=await send({kind:'v1.prepareStatus',jobId:id,after:jobSeq,positionMs:videoMs()});
 if(gen!==generation||id!==jobId)return;
 if(!r.ok||!('prepare' in r))return;          // the live stream reports a service that went away
 prep=r.prepare;
 const progress=prep.phase==='complete'||prep.phase==='failed'?null:prepFraction();
 overlay.progress(progress);
 button.set(settings.enabled,undefined,undefined,progress);
 idleStatus();
}

// ---------------------------------------------------------------- whole-video preparation
const mmss=(ms:number)=>{const s=Math.max(0,Math.floor(ms/1000));const h=Math.floor(s/3600),m=Math.floor(s/60)%60,x=String(s%60).padStart(2,'0');return h?`${h}:${String(m).padStart(2,'0')}:${x}`:`${m}:${x}`;};
/** How much of the video is prepared, 0..1 (sentences finished out of all found). */
function prepFraction(){return prep&&prep.total>0?prep.finished/prep.total:0;}

/** Asks the service to download and sign the whole video. False when that is not possible here. */
async function startPrepared(key:string,gen:number):Promise<boolean>{
 const r=await send({kind:'v1.prepare',videoKey:key,videoId:videoId!,keepRehearsal:settings.keepRehearsal,fromMs:videoMs()});
 if(gen!==generation){if(r.ok&&'jobId' in r)void send({kind:'v1.prepareClose',jobId:r.jobId});return true;}
 if(!r.ok||!('jobId' in r)){
  if(!r.ok&&r.failure!=='service_error'){onServiceFailure(r.failure);return true;}
  return false;                        // preparation turned off or unavailable: listen as it plays
 }
 jobId=r.jobId;jobSeq=0;prep=null;
 timeline=new RehearsalTimeline([]);
 mode='prepared';
 // Sentences already done for this video (earlier visit, other tab) play straight away.
 const saved=await send({kind:'v1.rehearsal',videoKey:key,fromMs:0,toMs:48*3600_000});
 if(gen!==generation)return true;
 if(saved.ok&&'plans' in saved)timeline.add(saved.plans,videoMs());
 jobTimer=setInterval(()=>void pollPrepared(),PREPARE_POLL_MS);
 setStatus('Getting the video’s audio…','busy');
 void pollPrepared();
 return true;
}

async function pollPrepared(){
 if(mode!=='prepared'||!jobId||!attachedVideo)return;
 const id=jobId,gen=generation,t=videoMs();
 const r=await send({kind:'v1.prepareStatus',jobId:id,after:jobSeq,positionMs:t});
 if(gen!==generation||id!==jobId)return;
 if(!r.ok){onServiceFailure(r.failure);return;}
 if(!('prepare' in r))return;
 for(const p of r.plans)jobSeq=Math.max(jobSeq,p.seq);
 timeline?.add(r.plans,videoMs());
 prep=r.prepare;
 if(prep.phase==='failed'){void fallBackToLive(prep.error);return;}
 preparedStatus();
}

/** Status while prepared: progress, how far ahead it is ready, and whether this part is signed. */
function preparedStatus(){
 if(mode!=='prepared')return;
 const t=videoMs();
 const p=prep;
 const progress=p&&p.phase!=='complete'?prepFraction():null;
 const set=(text:string,tone:StatusTone)=>{overlay.status(text,{tone});overlay.progress(progress);button.set(settings.enabled,TONE[tone],text,progress);};
 if(!p||p.phase==='downloading'){set('Getting the video’s audio…','busy');return;}
 if(p.phase==='finding_speech'){set('Finding the sentences…','busy');return;}
 if(p.phase==='complete'){set('Signing is ready for the whole video','live');return;}
 const pct=Math.round(prepFraction()*100);
 const ready=p.readyUntilMs;
 if(ready===null){set(`Ready from here to the end · ${pct}% of the video prepared`,'busy');return;}
 if(ready>t+1000){set(`Ready up to ${mmss(ready)} · ${pct}% prepared`,'busy');return;}
 set(`Preparing this part… ${pct}% of the video done`,'busy');
}

/** The audio could not be downloaded: say why, then listen as the video plays instead (slower). */
async function fallBackToLive(error:string|null){
 const why:Record<string,string>={downloader_missing:'The downloader (yt-dlp) is not installed on this computer',
  live_video:'This is a live video',too_long:'This video is over 3 hours long',no_speech:'No speech was found in this video'};
 const v=attachedVideo;
 if(!videoId||!v)return;
 await closeJob();
 const gen=generation;
 const key=await videoKey(videoId);
 await startLive(key,v,gen);
 if(gen===generation&&mode==='live'){
  setStatus(`${why[error??'']??'The video’s audio could not be downloaded'}, so signing follows as it plays (a few seconds behind).`,'note');
  noteUntil=Date.now()+8000;   // "Listening" used to replace it at once, so the reason was never seen
 }
}
async function closeJob(){
 if(jobTimer)clearInterval(jobTimer);jobTimer=null;
 const id=jobId;jobId=null;prep=null;guided=false;guideAskedAt=0;overlay.progress(null);button.set(settings.enabled,undefined,undefined,null);
 if(id)await send({kind:'v1.prepareClose',jobId:id});
}

// ---------------------------------------------------------------- live (fallback)
async function startLive(key:string,v:HTMLVideoElement,gen:number,prepareJobId?:string){
 if(settings.keepRehearsal){
  const r=await send({kind:'v1.rehearsal',videoKey:key,fromMs:0,toMs:24*3600_000});
  if(gen!==generation)return;
  if(r.ok&&'plans' in r&&r.plans.length>0){
   timeline=new RehearsalTimeline(r.plans);timeline.seek(videoMs());
   mode='rehearsal';setStatus(`Rehearsal: ${r.plans.length} saved sentences, signed in sync with speech`);
   return;
  }
  if(!r.ok&&r.failure!=='service_error'){onServiceFailure(r.failure);return;}
 }
 const r=await send({kind:'v1.open',videoKey:key,keepRehearsal:settings.keepRehearsal,...(prepareJobId?{prepareJobId}:{})});
 if(gen!==generation){if(r.ok&&'streamId' in r)void send({kind:'v1.close',streamId:r.streamId});return;}
 if(!r.ok||!('streamId' in r)){onServiceFailure(r.ok?'malformed':r.failure);if(mode==='connecting'){mode='offline';setStatus('Could not start signing. Retry?','warn',true);}return;}
 streamId=r.streamId;lastSeq=0;pending=0;queue.clear();queue.resetSeen();
 mode='live';
 await capture.start(v);
 if(gen!==generation)return;
 pollTimer=setInterval(()=>void poll(),POLL_MS);
 idleStatus();
}

async function closeStream(){
 await closeJob();
 if(pollTimer)clearInterval(pollTimer);pollTimer=null;
 const id=streamId;streamId=null;
 if(id)await send({kind:'v1.close',streamId:id});
}
async function stopAll(){
 generation++;
 capture.stop();
 await closeStream();
 queue.clear();catchUp.clear();timeline=null;noteUntil=0;
 void avatar?.stop();
}

/**
 * The avatar stands still while the video is paused and signs while it plays. Read from the video itself, also on
 * every tick and not only on its play and pause events: when another video is opened while this one is paused, it can
 * start to play before this script listens to it, and the avatar then stood still for good.
 */
function followVideo(){
 const v=attachedVideo;
 if(!v)return;
 overlay.setPlaying(!v.paused);
 avatar?.speed(v.paused&&!v.ended?0:1);
}
function attach(v:HTMLVideoElement){
 if(attachedVideo===v)return;
 detach();
 attachedVideo=v;contentMs=adPlaying()?0:v.currentTime*1000;
 for(const [name,fn] of handlers)v.addEventListener(name,fn);
 followVideo();
}
function detach(){
 if(attachedVideo)for(const [name,fn] of handlers)attachedVideo.removeEventListener(name,fn);
 attachedVideo=null;
}
const handlers:[string,()=>void][]=[
 ['play',()=>{void capture.resume();followVideo();idleStatus();}],
 // The end of the video also fires 'pause'; the last sentences are still signed (consecutive interpreting).
 ['pause',()=>{followVideo();if(!attachedVideo?.ended&&mode==='live')setStatus('Paused');}],
 ['seeking',()=>{
  capture.flush();
  const t=(attachedVideo?.currentTime??0)*1000;
  queue.clear();catchUp.clear();void avatar?.stop();overlay.gloss(null);
  if(mode==='live'&&streamId)void send({kind:'v1.reset',streamId,videoTimeMs:t});
  if(mode==='rehearsal'||mode==='prepared')timeline?.seek(t);
  if(mode==='prepared')void pollPrepared();      // work from the new spot first
 }],
];

async function mountOverlay(){
 if(overlay.host)return;
 avatar=new AvatarFrame();
 avatar.onReady=()=>{if(settings.view)void avatar?.view(settings.view);idleStatus();pump();rehearsalTick();};
 avatar.onBounds=b=>overlay.bounds(b);
 overlay.mount(avatar.iframe,{showWhy:settings.showWhy,keepRehearsal:settings.keepRehearsal,size:settings.size,backdrop:settings.backdrop,
  showGloss:settings.showGloss,anchor:settings.anchor??null,geometry:settings.geometry??null,...settings.view?{view:settings.view}:{}});
 overlay.setPlaying(!!findVideo()&&!findVideo()!.paused);
 overlay.place(layout());
 setStatus('Loading the signing avatar…','busy');
}
function unmountOverlay(){
 avatar?.dispose();avatar=null;
 overlay.unmount();
}

/**
 * What the service does with the audio (the consent list). A hosted server that is off is switched on first, which
 * takes about a minute. Null when the viewer moved on meanwhile (another video, or signing turned off).
 */
let asking=0;
async function disclosure(mayWake=true):Promise<V1Reply|null>{
 const gen=generation,ask=++asking;
 return reachServer({send,canWake:mayWake&&!!__SLG_WAKE_URL__,cancelled:()=>gen!==generation||ask!==asking,
  visible:()=>document.visibilityState==='visible',
  waiting:text=>{mode='waking';setStatus(text,'busy');}});
}
async function askConsent(){
 const asked=mode==='consent';
 const r=await disclosure();
 if(!r)return;
 if(!r.ok||!('disclosure' in r)){mode='offline';setStatus(OFFLINE,'warn',true);return;}
 captionsAgreed=r.disclosure.captions;
 if(settings.consent?.decision==='accepted'&&settings.consent.fingerprint===r.disclosure.fingerprint&&!asked){overlay.hideConsent();return;}
 mode='consent';setStatus('Waiting for your consent to process this video’s audio','note');
 overlay.showConsent(r.disclosure);
}

async function decide(fingerprint:string,decision:'accepted'|'declined'){
 settings=await save({consent:{fingerprint,decision}});
 overlay.hideConsent();
 if(decision==='declined'){mode='declined';await stopAll();setStatus('Audio processing declined. Click the signer, then Settings, to review.','note');return;}
 await begin();          // still inside the trusted click, so the AudioContext may start
}
async function withdraw(){
 await stopAll();
 settings=await save({consent:{fingerprint:settings.consent?.fingerprint??'0'.repeat(64),decision:'declined'}});
 mode='declined';setStatus('Audio consent withdrawn. Nothing is being processed.','note');
}

async function setEnabled(on:boolean){
 settings=await save({enabled:on});
 showToggle();
 if(on)await activate();else{await stopAll();unmountOverlay();mode='off';}
}

async function activate(){
 if(!settings.enabled||!videoId)return;
 await mountOverlay();
 const c=settings.consent;
 const declined='Audio processing declined. Click the signer, then Settings, to review.';
 // Someone who said no does not switch a stopped server on by opening a video; reviewing the choice does.
 const r=await disclosure(c?.decision!=='declined');
 if(!r)return;
 if(__SLG_WAKE_URL__&&!r.ok&&c?.decision==='declined'){mode='declined';setStatus(declined,'note');return;}
 if(!r.ok||!('disclosure' in r)){mode='offline';setStatus(OFFLINE,'warn',true);return;}
 captionsAgreed=r.disclosure.captions;
 if(c?.decision==='accepted'&&c.fingerprint===r.disclosure.fingerprint)await begin();
 else if(c?.decision==='declined'&&c.fingerprint===r.disclosure.fingerprint){mode='declined';setStatus(declined,'note');}
 else{mode='consent';setStatus('Waiting for your consent to process this video’s audio','note');overlay.showConsent(r.disclosure);}
}

async function onPage(){
 const page=classifyPage(location.href);
 const id=page.kind==='watch'?page.videoId:null;
 if(id===videoId)return;
 await stopAll();detach();
 videoId=id;
 if(!id){unmountOverlay();overlay.unmountToggle();button.remove();mode='off';return;}
 showToggle();
 if(settings.enabled)await activate();
}

function watchAds(){
 const ad=adPlaying();
 if(ad!==wasAd){
  wasAd=ad;capture.flush();
  if(!ad&&mode==='live'&&streamId&&attachedVideo)void send({kind:'v1.reset',streamId,videoTimeMs:attachedVideo.currentTime*1000});
  if(mode==='prepared'||mode==='rehearsal'){
   catchUp.clear();
   if(ad){void avatar?.stop();overlay.gloss(null);}
   else timeline?.seek(videoMs());           // an ad's own time may have run past sentences of the video
  }
  if(mode==='live'){if(ad)setStatus('Paused during the advertisement','note');else idleStatus();}
 }
 // YouTube may replace the <video> element; follow it.
 const v=findVideo();
 if(v&&attachedVideo&&v!==attachedVideo&&mode==='live'){void stopAll().then(()=>begin());}
 followVideo();
 rehearsalTick();
}

async function boot(){
 settings=await load();
 await onPage();
 for(const name of ['yt-navigate-finish','popstate'])window.addEventListener(name,()=>void onPage());
 setInterval(()=>{void onPage();watchAds();if(videoId)showToggle();if(overlay.host)overlay.place(layout());},250);
 document.addEventListener('fullscreenchange',()=>{overlay.fullscreen();overlay.place(layout());});
 chrome.storage.onChanged.addListener((changes,area)=>{
  if(area!=='local'||!changes['slgV1'])return;
  void load().then(s=>{
   const was=settings.consent;settings=s;
   if(was?.decision==='accepted'&&(s.consent?.decision!=='accepted'||s.consent.fingerprint!==was.fingerprint)&&(mode==='live'||mode==='rehearsal'||mode==='prepared')){
    void stopAll().then(()=>{mode='declined';setStatus('Audio consent changed in another tab. Nothing is being processed.','note');});
   }
  });
 });
 window.addEventListener('pagehide',()=>{void stopAll();});
}
void boot();
