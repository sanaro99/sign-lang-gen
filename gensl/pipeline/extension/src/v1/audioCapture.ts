/**
 * Captures the YouTube video's audio without changing what the viewer hears (Requirement 2).
 *
 * `video.captureStream()` copies the element's output; the page's own audio path is untouched.
 * The copy goes into this script's own AudioContext, through an AudioWorklet (captureWorklet.ts, loaded from
 * the extension's package) and a zero-gain node, so nothing extra is heard. Should the page ever refuse the
 * worklet module, the older ScriptProcessorNode is used instead (Chrome reports it as deprecated, but it works).
 * The extension never plays, pauses, seeks, mutes or changes the video.
 */
import { ChunkAssembler, Downsampler, rms } from './chunker';
import type { AudioChunk } from './protocol';

export interface CaptureEvents {
 chunk:(c:AudioChunk)=>void;
 /** Audio has been silent for `ms` while the video played unmuted. */
 silent:(ms:number)=>void;
 heard:()=>void;
 error:(reason:string)=>void;
}
type Capturable=HTMLVideoElement&{captureStream?:()=>MediaStream};

const SILENT_RMS=1e-4;
const WORKLET='capture-worklet.js';
/** The worklet's address in the extension's package; null outside an extension (tests). */
function workletUrl():string|null{
 try{return typeof chrome!=='undefined'&&chrome.runtime?.getURL?chrome.runtime.getURL(WORKLET):null;}catch{return null;}
}
export const SILENCE_REPORT_MS=5000;

export class AudioCapture {
 private ctx:AudioContext|null=null;
 private stream:MediaStream|null=null;
 private source:MediaStreamAudioSourceNode|null=null;
 private proc:AudioWorkletNode|ScriptProcessorNode|null=null;
 private sink:GainNode|null=null;
 private down:Downsampler|null=null;
 private assembler=new ChunkAssembler();
 private silentMs=0;
 private reported=false;
 private video:Capturable|null=null;
 private onTrack=()=>this.connectSource();
 private track:MediaStreamTrack|null=null;
 /** Set by the controller: whether audio should be forwarded right now (playing, no ad, consent). */
 gate:()=>boolean=()=>false;

 constructor(private readonly events:CaptureEvents){}

 /** Call from a trusted user gesture the first time, so the AudioContext may start. */
 async start(video:HTMLVideoElement):Promise<void>{
  this.stop();
  this.video=video as Capturable;
  if(typeof this.video.captureStream!=='function'){this.events.error('capture_unsupported');return;}
  try{this.stream=this.video.captureStream();}
  catch{this.events.error('capture_blocked');return;}
  const ctx=new AudioContext();
  this.ctx=ctx;
  this.down=new Downsampler(ctx.sampleRate);
  const tap=await this.tap(ctx);
  if(this.ctx!==ctx){try{tap.disconnect();}catch{}return;}     // stopped while the worklet loaded
  this.proc=tap;
  this.sink=ctx.createGain();this.sink.gain.value=0;
  this.proc.connect(this.sink);this.sink.connect(ctx.destination);
  this.stream.addEventListener('addtrack',this.onTrack);
  this.stream.addEventListener('removetrack',this.onTrack);
  this.connectSource();
  await this.resume();
 }
 /**
  * Connect the newest live audio track. Tracks appear once media is playing, and Chromium replaces them when
  * the media ends and plays again (or its source changes), so a source on an ended track is replaced.
  */
 private connectSource(){
  if(!this.ctx||!this.stream||!this.proc)return;
  const live=this.stream.getAudioTracks().filter(t=>t.readyState==='live');
  const track=live[live.length-1];
  if(this.source&&this.track&&this.track===track)return;
  try{this.source?.disconnect();}catch{}
  this.source=null;this.track=null;
  if(!track)return;
  this.source=this.ctx.createMediaStreamSource(new MediaStream([track]));
  this.track=track;
  this.source.connect(this.proc);
 }
 /** The node that hands audio blocks to this script: the worklet, or the older node if the page refuses it. */
 private async tap(ctx:AudioContext):Promise<AudioWorkletNode|ScriptProcessorNode>{
  const url=workletUrl();
  if(url&&ctx.audioWorklet){
   try{
    await ctx.audioWorklet.addModule(url);
    const node=new AudioWorkletNode(ctx,'gensl-tap',{numberOfInputs:1,numberOfOutputs:1,outputChannelCount:[1],
     channelCount:1,channelCountMode:'explicit',channelInterpretation:'speakers'});
    node.port.onmessage=(e:MessageEvent<Float32Array>)=>{if(this.proc===node)this.onAudio(e.data,ctx.sampleRate);};
    return node;
   }catch{/* fall through to the older node */}
  }
  const p=ctx.createScriptProcessor(4096,1,1);
  p.onaudioprocess=e=>this.onAudio(e.inputBuffer.getChannelData(0),e.inputBuffer.sampleRate);
  return p;
 }
 /** The AudioContext starts suspended without a user gesture; any later gesture (play) resumes it. */
 async resume(){try{if(this.ctx?.state==='suspended')await this.ctx.resume();}catch{}}
 get running(){return this.ctx?.state==='running';}

 /** Seek or ad boundary: drop partial audio so no chunk straddles the jump. */
 flush(){this.assembler.reset();this.down?.reset();this.silentMs=0;}

 private onAudio(data:Float32Array,sampleRate:number){
  const v=this.video;
  if(!v)return;
  if(!this.track||this.track.readyState!=='live')this.connectSource();
  const blockMs=data.length/sampleRate*1000;
  if(!this.gate()){this.flush();return;}
  const level=rms(data);
  if(level<SILENT_RMS&&!v.muted&&v.volume>0){
   this.silentMs+=blockMs;
   if(this.silentMs>=SILENCE_REPORT_MS&&!this.reported){this.reported=true;this.events.silent(this.silentMs);}
  }else if(level>=SILENT_RMS){
   if(this.reported){this.reported=false;this.events.heard();}
   this.silentMs=0;
  }
  const samples=this.down!.push(data);
  for(const c of this.assembler.push(samples,v.currentTime*1000,v.playbackRate||1))this.events.chunk(c);
 }

 stop(){
  if(this.proc&&'onaudioprocess' in this.proc)this.proc.onaudioprocess=null;
  else if(this.proc){this.proc.port.onmessage=null;this.proc.port.close();}
  try{this.source?.disconnect();this.proc?.disconnect();this.sink?.disconnect();}catch{}
  this.stream?.removeEventListener('addtrack',this.onTrack);
  this.stream?.removeEventListener('removetrack',this.onTrack);
  // Stopping the copied tracks ends the copy only; the video keeps playing with sound.
  for(const t of this.stream?.getTracks()??[])t.stop();
  void this.ctx?.close().catch(()=>{});
  this.ctx=null;this.stream=null;this.source=null;this.track=null;this.proc=null;this.sink=null;this.down=null;this.video=null;
  this.assembler.reset();this.silentMs=0;this.reported=false;
 }
}
