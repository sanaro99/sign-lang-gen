import type { PlaybackState, PlayerLayout, Rect, VideoInfo } from '../core/types';
const rect=(el:Element|null):Rect|null=>{
 if(!el)return null;const r=el.getBoundingClientRect();
 return r.width>0&&r.height>0?{x:r.x,y:r.y,width:r.width,height:r.height}:null;
};
export function player(){return document.querySelector<HTMLElement>('#movie_player');}
export function video(){return player()?.querySelector<HTMLVideoElement>('video')??null;}
export function readPlayer():{playback:PlaybackState|null;video:VideoInfo|null;layout:PlayerLayout} {
 const p=player(),v=video();
 const duration=v&&Number.isFinite(v.duration)?v.duration*1000:null;
 const live=v?.duration===Infinity || !!p?.querySelector('.ytp-live-badge[disabled]');
 return {video:v?{durationMs:duration,live}:null,
  playback:v?{timeMs:v.currentTime*1000,paused:v.paused,rate:v.playbackRate,buffering:!v.paused&&v.readyState<3,
    seeking:v.seeking,adPlaying:p?.classList.contains('ad-showing')??false,ended:v.ended,observedAt:performance.now()}:null,
  layout:{viewport:{width:innerWidth,height:innerHeight},playerRect:rect(p),controlsRect:rect(p?.querySelector('.ytp-chrome-bottom')??null),
   captionRect:rect(p?.querySelector('.caption-window-container')??null),fullscreen:!!document.fullscreenElement}};
}
export function focusPlayer(){const target=player()??video();if(target){if(!target.hasAttribute('tabindex'))target.tabIndex=-1;target.focus();}}
