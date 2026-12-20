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
  milk: ['Recovery','重抓','Recover the dropped milk carton','掉落后重新抓取牛奶盒',
    'At 3.4 s the gripper is forced open. The carton falls 6.1 cm. The policy picks it up again and puts it in the basket.',
    '第 3.4 秒强制打开夹爪，牛奶盒掉落 6.1 厘米。机械臂重新定位、抓取，再将其放入篮中。'],
  bowl: ['View shift','换视角','Move the black bowl to the plate','偏转视角下将黑碗放到盘中',
    'The main camera is rotated by +30°. The arm picks the bowl at the center of the table and sets it on the plate.',
    '主相机偏转 +30°，腕部相机保持不变。机械臂抓取桌面中央的黑碗并将其放到盘中。'],
  drawer: ['Drawer','拉抽屉','Open the middle drawer','拉开中间的抽屉',
    'The gripper aligns with the handle of the middle drawer, closes and pulls it toward the robot.',
    '机械臂定位柜子中层的把手，调整夹爪方向，闭合夹爪并拉开抽屉。'],
  bottle: ['Bottle','放酒瓶','Lift the bottle onto the cabinet','把酒瓶放上柜顶',
    'The robot picks up the wine bottle from the work surface and lifts it to a higher target on the cabinet.',
    '机械臂从操作台上抓起酒瓶，抬升并将其放置在柜子顶部。'],
  stove: ['Stove','开炉灶','Turn on the stove','打开炉灶',
    'The arm reaches the stove control and turns it until the simulator registers the stove as on.',
    '机械臂移动到炉灶开关处并操作旋钮，直至仿真器判定炉灶已开启。'],
  basket: ['Basket','放罐头','Place the soup can in the basket','将罐头放入篮中',
    'The policy selects the alphabet soup can among the groceries, grasps it and moves it into the basket.',
    '机械臂从多种物体中定位字母汤罐头，完成抓取、搬运和入篮操作。']
};
const labels = {
  native:['Original view','原始视角'],yaw_m30:['Camera −30°','主相机 −30°'],yaw_p30:['Camera +30°','主相机 +30°'],
  yaw:['Both yaw angles','左右偏转合计'],drop:['After a drop','实际掉落后'],
  native_spatial:['Spatial','空间关系'],native_object:['Object','物体识别与操作'],native_goal:['Goal','任务目标'],
  gain:['Action gain','动作增益'],combined:['Gain + yaw 30°','增益与视角偏转'],recovery:['Release protocol','松手实验全部场次'],timed:['Latency replay','延迟仿真']
};
const groups = {
  overview: [['native','yaw_m30','yaw_p30','yaw','drop'],
    'Each bar is the fraction of tasks completed. The pooled view combines both directions. Recovery is conditional on a fall of at least 4 cm after a forced release. The two systems dropped objects in different trials.',
    '条形表示任务成功率。左右偏转合计包含两个方向的场次。恢复率仅统计强制松手后物体实际掉落至少 4 厘米的场次，两种系统触发掉落的场次不同。'],
  suites: [['native_spatial','native_object','native_goal','native'],
    'Original view, ten tasks per suite with 50 initial states per task. RoboLumine leads on Object. OpenVLA leads on Spatial and Goal.',
    '原始视角下，每个套件包含 10 项任务，每项任务使用 50 个初态。RoboLumine 在 Object 套件领先，OpenVLA 在 Spatial 和 Goal 套件领先。'],
  stress: [['gain','combined','recovery','timed'],
    'Translation is scaled by 1.3 and rotation by 1.2 in gain tests. The release row includes every trial, even without a drop. Latency replay holds the previous command during measured inference time in a simulator.',
    '动作增益将平移放大至 1.3 倍，旋转放大至 1.2 倍。松手实验计入所有场次，包括未触发掉落的情况。延迟仿真在推理期间保持上一周期指令。']
};
function showTime() {
  const c=clips[active], step=Math.min(c.steps,Math.round((video.currentTime||0)*c.fps));
  $('#seek').value=step;
  $('#playhead').style.left=(100*step/c.steps)+'%';
  $('#duration').textContent=(step/c.fps).toFixed(2)+' / '+(c.steps/c.fps).toFixed(2)+' s';
}
function showClip(i, change=false) {
  active=i;
  const c=clips[i], info=clipInfo[c.id], path='media/'+c.id;
  if (change) {
    video.pause();
    video.poster=path+'.jpg';
    video.src=path+'.mp4';
    video.load();
  }
  video.setAttribute('aria-label', t('Scene and wrist camera replay. ','主相机和腕部相机回放。')+info[zh?5:4]);
  $('.key b').style.display=c.trigger==null?'none':'block';
  $('.key b + span').hidden=c.trigger==null;
  $('#ordinal').textContent='LIBERO · '+c.task.split('_')[1].toUpperCase()+'  /  0'+(i+1);
  $('#clipTitle').textContent=info[zh?3:2];
  $('#clipText').textContent=info[zh?5:4];
  $('#case').textContent=c.task.split('_').at(-1).toUpperCase()+' · '+t('Init ','初态 ')+c.initial+' · '+c.steps+t(' steps',' 步');
  $('#log').href=path+'.json';
  $('#download').href=path+'.mp4';
  $('#seek').max=c.steps;
  $('#seek').setAttribute('aria-label',t('Seek episode by simulator step','按仿真步跳转'));
  const mark=(start,length,tag)=>'<'+tag+' style="left:'+100*start/c.steps+'%;width:'+100*length/c.steps+'%"></'+tag+'>';
  $('#marks').innerHTML=c.plans.map(s=>mark(s,Math.min(4,c.steps-s),'i')).join('')+(c.trigger==null?'':mark(c.trigger,20,'b'));
  $$('#choices button').forEach((button,j)=>{
    button.setAttribute('aria-pressed',i===j);
    button.querySelector('span').textContent=clipInfo[clips[j].id][zh?1:0];
    button.title=clipInfo[clips[j].id][zh?3:2];
  });
  showTime();
}
function showPlot(key) {
  plot=key;
  const group=groups[key];
  $$('#tabs button').forEach(el=>el.setAttribute('aria-pressed',el.dataset.key===key));
  $('#bars').innerHTML=group[0].map(k=>{
    const rows=stats[k].map(([ok,n],idx)=>{
      const rate=(100*ok/n).toFixed(2);
      return '<div class="series" aria-label="'+(idx?'OpenVLA':'RoboLumine')+' '+rate+'%"><div><b style="width:'+rate+'%"></b></div><span>'+rate+'%</span><small>'+ok+' / '+n+'</small></div>';
    });
    return '<div class="group"><h3>'+t(...labels[k])+'</h3><div>'+rows.join('')+'</div></div>';
  }).join('');
  $('#svg').href='figures/'+key+'.svg';
  $('#note').textContent=group[zh?2:1];
}
function language() {
  document.documentElement.lang=t('en','zh');
  translations.forEach(([element,en,cn])=>element.textContent=t(en,cn));
  $('#lang').textContent=t('中文','EN');
  showClip(active);
  showPlot(plot);
}
clips.forEach((c,i)=>{
  const btn=document.createElement('button');
  btn.innerHTML='<div><img alt="" src="media/'+c.id+'.jpg"></div><span></span>';
  btn.addEventListener('click',()=>{if(i!==active) showClip(i,true);video.play().catch(()=>{});});
  $('#choices').append(btn);
});
$('#lang').onclick=()=>{zh=!zh;language()};
$$('#tabs button').forEach(el=>el.onclick=()=>showPlot(el.dataset.key));
video.addEventListener('timeupdate',showTime);
video.addEventListener('loadedmetadata',showTime);
$('#seek').addEventListener('input',e=>{
  const seconds=+e.target.value/clips[active].fps;
  if (video.readyState) {
    video.currentTime=seconds;
    showTime();
  } else {
    const scene=active;
    video.addEventListener('loadedmetadata',()=>{
      if(scene===active) video.currentTime=seconds;
    },{once:true});
    video.preload='metadata';
    video.load();
  }
});
language();
