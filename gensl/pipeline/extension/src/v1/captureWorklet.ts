/**
 * Audio worklet for AudioCapture (audioCapture.ts): hands the video's audio to the content script in blocks of
 * 4096 samples, the same size the older ScriptProcessorNode used. It runs on the browser's audio thread, so the
 * page's own work never delays the copy. Loaded from the extension's package (web-accessible to YouTube only).
 */
declare const AudioWorkletProcessor:{new():{readonly port:MessagePort}};
declare function registerProcessor(name:string,ctor:unknown):void;

const BLOCK=4096;

class GenslTap extends AudioWorkletProcessor {
 private buf=new Float32Array(BLOCK);
 private n=0;
 process(inputs:Float32Array[][]):boolean{
  const ch=inputs[0]?.[0];
  if(!ch)return true;                    // nothing connected yet (the video has no audio track until it plays)
  let i=0;
  while(i<ch.length){
   const take=Math.min(BLOCK-this.n,ch.length-i);
   this.buf.set(ch.subarray(i,i+take),this.n);
   this.n+=take;i+=take;
   if(this.n===BLOCK){
    this.port.postMessage(this.buf,[this.buf.buffer]);
    this.buf=new Float32Array(BLOCK);this.n=0;
   }
  }
  return true;
 }
}
registerProcessor('gensl-tap',GenslTap);
