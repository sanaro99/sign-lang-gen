/**
 * Reaching a hosted server that is switched off between viewers (deploy/aws/create-wake.sh): ask for it to be
 * switched on, then keep asking until it answers. Builds without a wake address just ask once.
 */
import type { V1Reply, V1Request } from './protocol';

export const POLL_MS=4000;
export const WAKE_EVERY_MS=20_000;       // asked again: a server that was just switching off can only start once it is off
export const SLOW_MS=4*60_000;
export const GIVE_UP_MS=12*60_000;       // a start that first installs new code takes several minutes
export const STARTING='Starting the signing server, about a minute…';
export const STILL_STARTING='Still starting; it may be installing an update…';

interface Deps {
 send:(m:V1Request)=>Promise<V1Reply>;
 canWake:boolean;
 /** The viewer moved on: another video, or signing turned off. */
 cancelled:()=>boolean;
 /** Only a tab somebody is looking at may switch the server on, since it costs money while it runs. */
 visible:()=>boolean;
 waiting:(text:string)=>void;
 now?:()=>number;
 sleep?:(ms:number)=>Promise<void>;
}

/** The service's disclosure reply once it answers, the failure when it does not, or null when cancelled. */
export async function reachServer(d:Deps):Promise<V1Reply|null>{
 const now=d.now??(()=>Date.now()),sleep=d.sleep??((ms:number)=>new Promise<void>(r=>setTimeout(r,ms)));
 const start=now();
 let wokeAt:number|null=null;
 for(;;){
  const r=await d.send({kind:'v1.disclosure'});
  if(d.cancelled())return null;
  // While it starts, the web server answers with an error before the service behind it is up.
  if(r.ok||!d.canWake||r.failure!=='service_unreachable'&&r.failure!=='service_error')return r;
  if(now()-start>GIVE_UP_MS)return r;
  if(d.visible()&&(wokeAt===null||now()-wokeAt>=WAKE_EVERY_MS)){
   const first=wokeAt===null;
   const w=await d.send({kind:'v1.wake'});
   if(d.cancelled())return null;
   if(!w.ok&&first)return r;             // nothing can switch it on: say so now
   wokeAt=now();
  }
  d.waiting(now()-start>SLOW_MS?STILL_STARTING:STARTING);
  await sleep(POLL_MS);
  if(d.cancelled())return null;
 }
}
