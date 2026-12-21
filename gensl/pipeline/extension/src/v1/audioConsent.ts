/**
 * Disclosure and fingerprint for audio processing (Requirement 12.1).
 *
 * Built from the Local_Service's `/v1/info` reply, which carries no audio or text. The fingerprint
 * changes when any recipient, location or data kind changes, so consent is asked again.
 */
import { sha256Hex } from '../core/consent';
import type { AudioDisclosure } from './protocol';

export type AudioDataKind='video_audio'|'video_address'|'caption_text'|'recognised_text'|'gloss';
export interface AudioRecipient {
 role:'generation_service'|'model_provider'|'signing_renderer';
 name:string; origin?:string; model?:string;
 declaredLocation:'this_device'|'remote';
 receives:AudioDataKind[];
}

const KIND_LABEL:Record<AudioDataKind,string>={video_audio:'audio of the current video',
 video_address:'which video you are watching, to download its whole audio from YouTube and prepare the signing ahead of time',
 caption_text:'the video\u2019s captions, read from YouTube\u2019s player in this browser, to translate the signing ahead of time',
 recognised_text:'text recognised from that audio',gloss:'ASL gloss and signing plans'};
const ROLE_LABEL:Record<AudioRecipient['role'],string>={generation_service:'Local service',
 model_provider:'Translation model',signing_renderer:'Signing avatar'};

/** The avatar runs inside the extension, on this device. */
export const AVATAR_RECIPIENT:AudioRecipient={role:'signing_renderer',name:'Bruce 3D signing avatar (in this extension)',
 declaredLocation:'this_device',receives:['gloss']};

export class InfoError extends Error {}

/** Validates the parts of `/v1/info` the disclosure needs. Throws InfoError. */
export function recipientsFromInfo(raw:unknown,serviceOrigin:string):AudioRecipient[]{
 const info=raw as {contractVersion?:unknown;recipients?:unknown;prepare?:{available?:unknown;captions?:unknown}}|null;
 const prepares=info?.prepare?.available===true;
 const captions=info?.prepare?.captions===true;
 if(!info||info.contractVersion!=='1'||!Array.isArray(info.recipients)||info.recipients.length===0||info.recipients.length>8)
  throw new InfoError('Service info is not contract v1');
 const out:AudioRecipient[]=[];
 for(const r of info.recipients as Record<string,unknown>[]){
  const role=r['role'],name=r['name'],loc=r['declaredLocation'];
  if(role!=='generation_service'&&role!=='model_provider')throw new InfoError('Unknown recipient role');
  if(typeof name!=='string'||!name.trim()||name.length>200)throw new InfoError('Recipient has no name');
  if(loc!=='this_device'&&loc!=='remote')throw new InfoError('Recipient has no declared location');
  const receives:AudioDataKind[]=role==='generation_service'
   ?['video_audio',...(prepares?['video_address' as const]:[]),...(captions?['caption_text' as const]:[])]
   :['recognised_text',...(captions?['caption_text' as const]:[])];
  const rec:AudioRecipient={role,name,declaredLocation:loc,receives};
  if(role==='generation_service')rec.origin=serviceOrigin;
  else if(typeof r['origin']==='string')rec.origin=r['origin'];
  if(typeof r['model']==='string')rec.model=r['model'];
  out.push(rec);
 }
 if(!out.some(r=>r.role==='generation_service'))throw new InfoError('No local service listed');
 return out;
}

export function canonical(recipients:readonly AudioRecipient[]):string{
 const rows=recipients.map(r=>({role:r.role,name:r.name,origin:r.origin??null,model:r.model??null,
  declaredLocation:r.declaredLocation,receives:[...new Set(r.receives)].sort()}))
  .sort((a,b)=>JSON.stringify(a)<JSON.stringify(b)?-1:1);
 return JSON.stringify({purpose:'audio_to_asl_v1',recipients:rows});
}

export async function buildAudioDisclosure(recipients:readonly AudioRecipient[]):Promise<AudioDisclosure>{
 const all=[...recipients,AVATAR_RECIPIENT];
 const allOnDevice=all.every(r=>r.declaredLocation==='this_device');
 const lines=all.map(r=>{
  const id=[`${ROLE_LABEL[r.role]}: ${r.name}`];
  if(r.model)id.push(`model ${r.model}`);
  if(r.origin)id.push(`at ${r.origin}`);
  return `${id.join(', ')}. Location: ${r.declaredLocation==='this_device'?'this device':'off this device'}. Receives: ${r.receives.map(k=>KIND_LABEL[k]).join(', ')}.`;
 });
 const downloads=all.some(r=>r.receives.includes('video_address'));
 const captions=all.some(r=>r.receives.includes('caption_text'));
 const summary=allOnDevice
  ?'The audio of the video you are watching is processed on this computer. Nothing is sent off your device. Audio is kept in memory only and discarded once each sentence is processed.'
   +(captions?' To translate ahead of time, the video\u2019s captions are read from YouTube\u2019s player in this browser and sent to the local service.':'')
   +(downloads?' To have the signing ready ahead of time, the local service downloads the video\u2019s whole audio from YouTube; the downloaded file is deleted as soon as it is read.':'')
  :'The audio of the video you are watching, or text recognised from it, will be sent off your device to the recipients below.';
 return {fingerprint:await sha256Hex(canonical(all)),summary,lines,allOnDevice,captions};
}
