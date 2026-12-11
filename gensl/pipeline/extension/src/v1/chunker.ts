/**
 * Captured audio to 16 kHz Int16 chunks tagged with video-clock times (design section 1).
 * Pure: no Web Audio here, so it is unit tested directly.
 */
import type { AudioChunk } from './protocol';

export const OUT_RATE=16000;
export const CHUNK_SAMPLES=4000;          // 250 ms

/** Box-filter decimator: each output sample averages the input samples it spans. */
export class Downsampler {
 private readonly ratio:number;
 private carry:Float32Array=new Float32Array(0);
 private pos=0;                          // position of the next output sample, in carry samples
 constructor(readonly inRate:number){
  if(!(inRate>=OUT_RATE))throw new RangeError('Input rate must be at least 16 kHz');
  this.ratio=inRate/OUT_RATE;
 }
 push(input:Float32Array):Int16Array{
  const x=new Float32Array(this.carry.length+input.length);
  x.set(this.carry);x.set(input,this.carry.length);
  const out:number[]=[];
  const half=this.ratio/2;
  while(this.pos+half<=x.length){
   const a=Math.max(0,Math.floor(this.pos-half)),b=Math.min(x.length,Math.ceil(this.pos+half));
   let s=0;for(let i=a;i<b;i++)s+=x[i]!;
   const v=b>a?s/(b-a):0;
   out.push(Math.max(-32768,Math.min(32767,Math.round(v*32767))));
   this.pos+=this.ratio;
  }
  const keepFrom=Math.max(0,Math.floor(this.pos-half)-1);
  this.carry=x.slice(keepFrom);
  this.pos-=keepFrom;
  return Int16Array.from(out);
 }
 reset(){this.carry=new Float32Array(0);this.pos=0;}
}

interface Pending {samples:Int16Array; videoStartMs:number; videoEndMs:number}

/** Collects downsampled blocks into fixed 250 ms chunks; times are interpolated within each block. */
export class ChunkAssembler {
 private parts:Pending[]=[];
 private queued=0;
 private seq=0;
 /** `videoEndMs` is the video time at the end of the block; `rate` the playback rate during it. */
 push(samples:Int16Array,videoEndMs:number,rate:number):AudioChunk[]{
  if(samples.length===0)return [];
  const spanMs=samples.length/OUT_RATE*1000*rate;
  this.parts.push({samples,videoStartMs:Math.max(0,videoEndMs-spanMs),videoEndMs});
  this.queued+=samples.length;
  const out:AudioChunk[]=[];
  while(this.queued>=CHUNK_SAMPLES)out.push(this.take(CHUNK_SAMPLES));
  return out;
 }
 private take(n:number):AudioChunk{
  const buf=new Int16Array(n);let filled=0;let start=NaN,end=NaN;
  while(filled<n){
   const p=this.parts[0]!;
   const need=n-filled,use=Math.min(need,p.samples.length);
   const t=(i:number)=>p.videoStartMs+(p.videoEndMs-p.videoStartMs)*(i/p.samples.length);
   if(Number.isNaN(start))start=t(0);
   buf.set(p.samples.subarray(0,use),filled);
   end=t(use);
   filled+=use;
   if(use===p.samples.length)this.parts.shift();
   else this.parts[0]={samples:p.samples.subarray(use),videoStartMs:t(use),videoEndMs:p.videoEndMs};
  }
  this.queued-=n;
  return {seq:this.seq++,videoStartMs:round1(start),videoEndMs:round1(Math.max(end,start)),sampleRate:16000,pcm16:toBase64(buf)};
 }
 reset(){this.parts=[];this.queued=0;}
}

const round1=(v:number)=>Math.round(v*10)/10;

export function toBase64(samples:Int16Array):string{
 const bytes=new Uint8Array(samples.length*2);
 const view=new DataView(bytes.buffer);
 for(let i=0;i<samples.length;i++)view.setInt16(i*2,samples[i]!,true);
 let s='';
 for(let i=0;i<bytes.length;i+=0x8000)s+=String.fromCharCode(...bytes.subarray(i,i+0x8000));
 return btoa(s);
}

/** Root-mean-square of a block, used for the silence (DRM) check. */
export function rms(block:Float32Array):number{
 let s=0;for(let i=0;i<block.length;i++)s+=block[i]!*block[i]!;
 return block.length?Math.sqrt(s/block.length):0;
}
