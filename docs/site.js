'use strict';
const {stats, clips} = window.EXPERIMENT;
const $ = s => document.querySelector(s);
const $$ = s => [...document.querySelectorAll(s)];
const video = $('#movie');
const translations = $$('[data-zh]').map(el => [el, el.textContent, el.dataset.zh]);
let zh = navigator.language.startsWith('zh');
let active = 0;
let plot = 'overview';
const t = (en, cn) => zh ? cn : en;
const clipInfo = {
  milk: ['Recover the milk','掉落重抓','Recover the dropped milk carton','掉落后重新抓取牛奶盒',
    'At 3.4 s the gripper is forced open. The carton falls 6.1 cm. The policy picks it up again and puts it in the basket.',
    '第 3.4 秒强制打开夹爪，牛奶盒掉落 6.1 厘米。机械臂重新定位、抓取，再将其放入篮中。'],
  bowl: ['Place the bowl','偏转视角取碗','Move the black bowl to the plate','偏转视角下将黑碗放到盘中',
    'The main camera is rotated by +30°. The arm picks the bowl at the center of the table and sets it on the plate.',
    '主相机偏转 +30°，腕部相机保持不变。机械臂抓取桌面中央的黑碗并将其放到盘中。'],
  drawer: ['Open the drawer','拉开抽屉','Open the middle drawer','拉开中间的抽屉',
    'The gripper aligns with the handle of the middle drawer, closes and pulls it toward the robot.',
    '机械臂定位柜子中层的把手，调整夹爪方向，闭合夹爪并拉开抽屉。'],
  bottle: ['Lift the bottle','抬升酒瓶','Lift the bottle onto the cabinet','把酒瓶放上柜顶',
    'The robot picks up the wine bottle from the work surface and lifts it to a higher target on the cabinet.',
    '机械臂从操作台上抓起酒瓶，抬升并将其放置在柜子顶部。'],
  stove: ['Turn the knob','旋转开关','Turn on the stove','打开炉灶',
    'The arm reaches the stove control and turns it until the simulator registers the stove as on.',
    '机械臂移动到炉灶开关处并操作旋钮，直至仿真器判定炉灶已开启。'],
  basket: ['Sort the can','罐头入篮','Place the soup can in the basket','将罐头放入篮中',
    'The policy selects the alphabet soup can among the groceries, grasps it and moves it into the basket.',
    '机械臂从多种物体中定位字母汤罐头，完成抓取、搬运和入篮操作。']
};
const labels = {
  native:['Original view','原始视角'],yaw_m30:['Camera −30°','主相机 −30°'],yaw_p30:['Camera +30°','主相机 +30°'],
  yaw:['Combined ±30°','左右偏转合计'],drop:['After a drop','实际掉落后'],
  native_spatial:['Spatial','空间关系'],native_object:['Object','物体识别与操作'],native_goal:['Goal','任务目标'],
  gain:['Action gain','动作增益'],combined:['Gain + yaw 30°','增益与视角偏转'],recovery:['Forced release','松手实验全部场次'],timed:['Latency replay','延迟仿真']
};
const plots = {
  overview: {
    keys:['native','yaw_m30','yaw_p30','yaw','drop'],
    headline:['Success with a rotated camera','主相机偏转后的成功率'],
    key:'yaw', clip:'bowl', link:['Watch the +30° trial','观看偏转 30° 的回放'],
    text:['RoboLumine completes 70.8% of tasks across both camera shifts, close to its original 73.2%. OpenVLA completes 4.1% after the shift.',
          '主相机向左或向右偏转 30° 后，RoboLumine 的成功率为 70.8%，接近原始视角的 73.2%。相同视角变化下，OpenVLA 的成功率为 4.1%。'],
    note:['Task success by view. The last row covers trials where the object fell at least 4 cm after release.',
          '末行仅统计强制松手后物体实际掉落至少 4 厘米的场次。']
  },
  suites: {
    keys:['native_spatial','native_object','native_goal','native'],
    headline:['Success on LIBERO-Object','LIBERO-Object 套件成功率'],
    key:'native_object',clip:'basket',link:['Watch the object selection','观看罐头分拣回放'],
    text:['The arm must pick out a specific object among similar items. It succeeds in 414 of 500 trials, compared with 329 for OpenVLA.',
          '机械臂从多种相似物体中找到指定目标，再将其放到指定位置。在 500 次仿真中，RoboLumine 成功 414 次，OpenVLA 成功 329 次。'],
    note:['Original view. Each suite includes ten tasks with 50 initial states per task.',
          '原始视角下，每个套件包含 10 项任务，每项任务使用 50 个初态。']
  },
  stress: {
    keys:['gain','combined','recovery','timed'],
    headline:['Success after a forced release','强制松手实验成功率'],
    key:'recovery',clip:'milk',link:['Replay the milk drop','回看牛奶盒掉落'],
    text:['The gripper is forced open during the lift. RoboLumine completes 72 of 100 trials. When the object falls at least 4 cm, it recovers in 70 of 83 cases.',
          '在搬运中强制打开夹爪，RoboLumine 在 100 次实验中完成 72 次任务。其中，物体实际掉落至少 4 厘米的场次有 83 次，成功恢复 70 次。'],
    note:['Gain scales translation by 1.3 and rotation by 1.2. Latency replay holds the last command during inference.',
          '动作增益将平移放大至 1.3 倍、旋转放大至 1.2 倍。延迟仿真在推理期间保持上一条指令。']
  }
};
const rate = ([ok, n], places=1) => (100*ok/n).toFixed(places);
const clip = () => clips[active];
const simStep = () => Math.min(clip().steps, Math.round(video.currentTime*clip().fps));
let speed = 1;
let frameRequest = 0;
function paintTime() {
  const c=clip(), step=simStep();
  $('#duration').textContent=(step/c.fps).toFixed(2)+' / '+(c.steps/c.fps).toFixed(2);
  $('#track').style.setProperty('--time', 100*step/c.steps+'%');
  $('#seek').value=step;
  $('#seek').setAttribute('aria-valuetext', (step/c.fps).toFixed(2)+t(' seconds',' 秒'));
  const forced=c.trigger!==null && step>=c.trigger && step<c.trigger+c.fps;
  const planning=c.plans.some(k=>step>=k && step<k+4);
  const signal=$('#signal');
  signal.hidden=!(planning||forced) || video.ended || !step;
  const desc=forced?t('Forced release','强制松手'):t('Plan','规划');
  if(signal.textContent!==desc) signal.textContent=desc;
  signal.classList.toggle('planning',!forced);
}
let lastStep=-1;
function tick(){
  if (lastStep!==simStep()) {
    lastStep=simStep();
    paintTime();
  }
  if (!video.paused && !video.ended) frameRequest=requestAnimationFrame(tick);
}
function paintState(){
  const playing=!video.paused && !video.ended;
  $('#player').classList.toggle('playing', playing);
  $('#toggle use').setAttribute('href',playing?'#pause':'#play');
  $('#toggle').setAttribute('aria-label',playing?t('Pause','暂停'):t('Play','播放'));
  lastStep=-1;
  cancelAnimationFrame(frameRequest);
  tick();
}
function play(){
  video.playbackRate=speed;
  video.play().catch(err=>{
    if(err.name!=='AbortError'){
      if(err.name==='NotAllowedError') {paintState();return}
      video.controls=true;
      $('#hit').hidden=true;
      paintState();
    }
  });
}
function togglePlayback(){if(video.paused || video.ended) play();else video.pause()}
function seek(step,resume=false){
  const c=clip();
  const set=()=>{
    if(c!==clip()) return;
    video.currentTime=step/c.fps;
    paintTime();
  };
  if (video.readyState>0) set();
  else video.addEventListener('loadedmetadata',set,{once:true});
  if (resume) play();
}
function showClip(i){
  const change=active!==i;
  active=i;
  const c=clip(), info=clipInfo[c.id], path='media/'+c.id;
  if(change) {
    video.pause();
    video.poster=path+'.jpg';
    video.src=path+'.mp4';
    video.load();
  }
  video.setAttribute('aria-label', t('Scene and wrist cameras. ','主相机和腕部相机。')+info[zh?5:4]);
  $('#ordinal').textContent='0'+(i+1)+' / '+c.task.split('_')[1].toUpperCase();
  $('#clipTitle').textContent=info[zh?3:2];
  $('#clipText').textContent=info[zh?5:4];
  $('#log').href=path+'.json';
  $('#download').href=path+'.mp4';
  $('#jump').hidden=c.trigger===null;
  $('#seek').max=c.steps;
  $('#seek').setAttribute('aria-label',t('Seek episode','跳转回放位置'));
  const mark=(s,tag)=>'<'+tag+' style="left:'+100*s/c.steps+'%"></'+tag+'>';
  $('#marks').innerHTML=c.plans.map(s=>mark(s,'i')).join('')+(c.trigger===null?'':mark(c.trigger,'b'));
  $$('#choices button').forEach((button,j)=>{
    const d=clips[j], item=clipInfo[d.id];
    button.setAttribute('aria-pressed',String(i===j));
    button.querySelector('span').textContent=item[zh?1:0];
    const variant=d.trigger!==null?t('Recovery','恢复'):d.yaw?'+30°':d.task.split('_')[1];
    button.querySelector('small').textContent=variant+' · '+(d.steps/d.fps).toFixed(2)+' s';
    button.title=item[zh?3:2];
  });
  paintState();
}
function showPlot(key){
  $('#bars').classList.toggle('changed',plot!==key);
  plot=key;
  const group=plots[key];
  $$('#tabs button').forEach(el=>el.setAttribute('aria-pressed',String(el.dataset.key===key)));
  $('#insight strong').innerHTML=rate(stats[group.key][0])+'<small>%</small>';
  $('#insight h3').textContent=t(...group.headline);
  $('#insight p').textContent=t(...group.text);
  $('#related span').textContent=t(...group.link);
  $('#bars').innerHTML=group.keys.map(k=>{
    const rows=stats[k].map(([ok,n],idx)=>{
      const value=rate([ok,n],2);
      return '<div class="series" aria-label="'+(idx?'OpenVLA':'RoboLumine')+' '+value+'%"><div><b style="width:'+value+'%"></b></div><span>'+value+'%</span><small>'+ok+' / '+n+'</small></div>';
    });
    return '<div class="group"><h3>'+t(...labels[k])+'</h3><div>'+rows.join('')+'</div></div>';
  }).join('');
  $('#svg').href='figures/'+key+'.svg';
  $('#note').textContent=t(...group.note);
}
function language() {
  document.documentElement.lang=t('en','zh-CN');
  translations.forEach(([el,en,cn])=>el.textContent=t(en,cn));
  $('#lang span').textContent=t('中文','EN');
  $('#choices').setAttribute('aria-label',t('Rollouts','操作回放'));
  $('#tabs').setAttribute('aria-label',t('Results','实验结果'));
  $('#speed').setAttribute('aria-label',t('Playback speed','播放速度'));
  $('#full').setAttribute('aria-label',t('Toggle fullscreen','切换全屏'));
  showClip(active);
  showPlot(plot);
}
clips.forEach((c,i)=>{
  const btn=document.createElement('button');
  btn.type='button';
  btn.innerHTML='<img alt="" loading="lazy" src="media/'+c.id+'.jpg"><div><span></span><small></small></div><svg class="ic" aria-hidden="true"><use href="#play"/></svg>';
  btn.addEventListener('click',()=>{
    if(i===active) seek(0,true);
    else {showClip(i);play()}
  });
  $('#choices').append(btn);
});
$$('[data-rate]').forEach(el=>el.firstChild.textContent=rate(stats[el.dataset.rate][0]));
$('#lang').onclick=()=>{zh=!zh;language()};
$$('#tabs button').forEach(el=>el.onclick=()=>showPlot(el.dataset.key));
$('#related').onclick=()=>{
  showClip(clips.findIndex(c=>c.id===plots[plot].clip));
  seek(clip().trigger===null?0:clip().trigger-clip().fps,true);
};
$('#watch').onclick=()=>{if(video.paused) play()};
$('#plan').onclick=()=>seek(clip().plans.find(k=>k>simStep())??0,true);
$('#jump').onclick=()=>seek(Math.max(0,clip().trigger-clip().fps),true);
$('#hit').onclick=togglePlayback;
$('#toggle').onclick=togglePlayback;
$('#speed').onclick=()=>{
  speed=speed===1 ? 0.5 : speed===0.5 ? 1.5 : 1;
  video.playbackRate=speed;
  $('#speed').textContent=speed+'×';
};
const player=$('#player');
$('#full').onclick=()=>{
  if(document.fullscreenElement) document.exitFullscreen();
  else if(document.webkitFullscreenElement) document.webkitExitFullscreen();
  else if(player.requestFullscreen && document.fullscreenEnabled) player.requestFullscreen();
  else if(player.webkitRequestFullscreen && document.webkitFullscreenEnabled) player.webkitRequestFullscreen();
  else if(video.webkitEnterFullscreen) video.webkitEnterFullscreen();
};
$('#full').hidden=!(document.fullscreenEnabled || document.webkitFullscreenEnabled || video.webkitEnterFullscreen);
$('#seek').oninput=e=>seek(+e.target.value);
['play','pause','ended','loadedmetadata','seeked'].forEach(ev=>video.addEventListener(ev,paintState));
language();
video.controls=false;
