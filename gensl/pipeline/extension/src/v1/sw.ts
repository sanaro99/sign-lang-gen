/** Service worker for the audio-driven overlay (contract v1). */
import { createV1Router } from './router';
import { KEY, load, sanitize } from './settings';

// A hosted service asks for a shared token (build --access-token); a local one gets none.
const fetcher:typeof fetch=__SLG_ACCESS_TOKEN__?(input,init)=>{
 const headers=new Headers(init?.headers);headers.set('X-SLG-Token',__SLG_ACCESS_TOKEN__);
 return fetch(input,{...init,headers});
}:fetch.bind(globalThis);
const router=createV1Router({fetcher,origin:__SLG_SERVICE_ORIGIN__,wakeUrl:__SLG_WAKE_URL__,
 flavor:__SLG_DEV__?'dev':'demo',loadConsent:async()=>(await load()).consent??null});

chrome.runtime.onMessage.addListener((input:unknown,sender,respond)=>{
 if(sender.id!==chrome.runtime.id||sender.frameId!==0||!sender.tab?.id||!sender.url?.startsWith('https://www.youtube.com/')){
  respond({ok:false,failure:'consent_blocked'});
  return false;
 }
 void router.route(input,String(sender.tab.id)).then(respond).catch(()=>respond({ok:false,failure:'service_unreachable'}));
 return true;
});
chrome.storage.onChanged.addListener((changes,area)=>{
 if(area!=='local'||!changes[KEY])return;
 const before=sanitize(changes[KEY].oldValue).consent,after=sanitize(changes[KEY].newValue).consent;
 if(after?.decision!=='accepted'||(before&&before.fingerprint!==after.fingerprint))void router.closeAll();
});
chrome.tabs.onRemoved.addListener(tabId=>{void router.closeAll(String(tabId));});
