/**
 * Contract v1 between the content script, the service worker and the Local_Service
 * (.kiro/specs/asl-interpreter-avatar/design.md section 2).
 */
import type { CaptionTrack } from './captionsBridge';

/** One 250 ms chunk of 16 kHz mono PCM with its video-clock span. */
export interface AudioChunk {
 seq:number;
 videoStartMs:number;
 videoEndMs:number;
 sampleRate:16000;
 /** Little-endian Int16 samples, base64. */
 pcm16:string;
}

export interface PlannedSignJson {
 gloss:string; tokenIndex:number; startMs:number; durationMs:number; holdMs:number;
 size:number; tempo:number; tension:number; mouth:string|null; cues:string[];
}
export interface GrammarJson {type:string; startMs:number; endMs:number; intensity:number; cues:string[]}
export interface DeliverySummary {
 voiceLevel:string; effort:number; rateRatio:number; arousal:number; valence:number; contour:string;
 emphasised:string[]; speaker?:string; hesitations:number; pauses:number;
}
/** Motion handoff slg-motion/1 (generation-service voice/motion.py, design §8): played by the avatar as is. */
export const MOTION_VERSION='slg-motion/1';
export interface MotionSignJson {
 gloss:string; raw:string; kind:'clip'|'fingerspell'|'procedural'|'missing';
 startMs:number; durationMs:number; holdMs:number; size:number; tension:number;
 space:number[]; aimYawDeg:number; referents:string[]; notes:string[];
 direction:{verb:string;form:string;agent:string;recipient:string;basis:string}|null;
 clip?:string; letters?:string[]; procedural?:string;
}
export interface MotionReferentJson {id:string; label:string; kind:string; locus:{yawDeg:number}}
export interface MotionHandoff {
 version:typeof MOTION_VERSION;
 label:string;
 utteranceId:string;
 durationMs:number;
 transcript:{text:string; words:{index:number;text:string;startMs:number;endMs:number}[]};
 gloss:string;
 signir:{status:string;[k:string]:unknown}|null;
 speaker:{id:string;referent:string|null;addressee:string|null};
 referents:MotionReferentJson[];
 ambiguous:{word:string;index?:number;reason:string}[];
 unsupported:{gloss:string;kind:string;reason:string}[];
 coverage:Record<string,number>;
 signs:MotionSignJson[];
 bones:string[];
 clips:Record<string,{key:string;frames:number;fps:number;bones:number;q16:string}>;
 face:{stepMs:number;startMs:number;channels:string[];frames:number[][]};
}

/** One entry from GET /v1/streams/{id}/plans. */
export interface ServicePlan {
 seq:number;
 utteranceId:string;
 outcome:'ok'|'truncated'|'empty_gloss'|'failed'|'skipped';
 reason?:string;
 english?:string;
 gloss?:string;
 videoStartMs:number;
 videoEndMs:number;
 delivery?:DeliverySummary;
 missingSigns?:string[];
 plan?:{
  signs:PlannedSignJson[];
  grammar:GrammarJson[];
  endMs:number;
  omitted:{gloss:string}[];
  kinematics:{size:number;tempo:number;tension:number};
  roleShift:{speaker:string;bodyYawDeg:number}|null;
 };
 motion?:MotionHandoff;
 timings?:Record<string,number>;
}
export interface StreamStatus {
 epoch:number; pending:number; bufferedMs:number; chunks:number; utterances:number; plans:number;
 empty:number; failed:number; skippedBacklog:number; resets:number;
}

/** Content script -> service worker. */
export type V1Request =
 | {kind:'v1.disclosure'}
 // Hosted builds with a wake address: asks AWS to switch the server on. Carries nothing about the viewer or video.
 | {kind:'v1.wake'}
 // prepareJobId: a caption preparation job for this video, whose glosses the stream signs with the live voice.
 | {kind:'v1.open'; videoKey:string; keepRehearsal:boolean; prepareJobId?:string}
 | {kind:'v1.audio'; streamId:string; chunk:AudioChunk}
 | {kind:'v1.reset'; streamId:string; videoTimeMs:number}
 | {kind:'v1.plans'; streamId:string; after:number}
 | {kind:'v1.rehearsal'; videoKey:string; fromMs:number; toMs:number}
 | {kind:'v1.close'; streamId:string}
 // Whole-video preparation: the service downloads the video's audio once and signs it all in the background.
 // With captions (read from YouTube's player in this browser) nothing is downloaded: see captionsBridge.ts.
 | {kind:'v1.prepare'; videoKey:string; videoId:string; keepRehearsal:boolean; fromMs:number; captions?:CaptionTrack}
 | {kind:'v1.prepareStatus'; jobId:string; after:number; positionMs:number}
 | {kind:'v1.prepareClose'; jobId:string};

/** Progress of a whole-video preparation (service voice/prepare.py). */
export interface PrepareStatus {
 phase:'downloading'|'finding_speech'|'signing'|'complete'|'failed';
 error:string|null;
 total:number; finished:number;
 /** Every sentence from the viewer's position up to this video time is ready; null: to the end. */
 readyUntilMs:number|null;
 durationMs:number|null;
}

export type V1Failure = 'consent_blocked'|'service_unreachable'|'service_error'|'stub_refused'|'malformed';

export interface AudioDisclosure {
 fingerprint:string;
 summary:string;
 lines:string[];
 allOnDevice:boolean;
 /** The viewer is told that the video's captions are read and sent (only then are they). */
 captions:boolean;
}

export type V1Reply =
 | {ok:true; disclosure:AudioDisclosure}
 | {ok:true; server:string}
 | {ok:true; streamId:string}
 | {ok:true; plans:ServicePlan[]; status?:StreamStatus}
 | {ok:true; jobId:string}
 | {ok:true; plans:ServicePlan[]; prepare:PrepareStatus}
 | {ok:true}
 | {ok:false; failure:V1Failure};

export const STREAM_ID=/^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/;
export const VIDEO_KEY=/^[0-9a-f]{32}$/;
/** A YouTube video id (sent to the service only for whole-video preparation). */
export const VIDEO_ID=/^[A-Za-z0-9_-]{11}$/;
/** 2 s of 16 kHz Int16 audio, base64 (4 characters per 3 bytes). */
export const MAX_PCM16_BASE64=Math.ceil(2*16000*2/3)*4;
