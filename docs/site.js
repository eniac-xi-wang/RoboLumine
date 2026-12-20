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
  milk: ['Recover the milk','掉落重抓'],
  bowl: ['Place the bowl','偏转视角取碗'],
  drawer: ['Open the drawer','拉开抽屉'],
  bottle: ['Lift the bottle','抬升酒瓶'],
  stove: ['Turn the knob','旋转开关'],
  basket: ['Sort the can','罐头入篮']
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
const simStep = () => Math.min(clip().steps, Math.floor(video.currentTime*clip().fps+0.0001));
let speed = 1;
let frameRequest = 0;
const axes=['X','Y','Z','rx','ry','rz','G'];
const signed=n=>n>0?'+'+n:String(n);
let original=false;
let currentPlan=-1, currentTick=-1;

const meters=axes.slice(0,6).map(axis=>{
  const el=document.createElement('div');
  el.innerHTML='<span>'+axis+'</span><div><b></b></div><strong></strong>';
  $('#axes').append(el);
  return {bar:el.querySelector('b'),value:el.querySelector('strong')};
});
// The figure uses one episode's actual planning observations and control tokens.
const example=clips.findIndex(c=>c.id==='bowl');
function drawTrace(c) {
  const count=c.actions.length;
  $('#numPlans').textContent=c.plans.length;
  $('#numCommands').textContent=count;
  const group=step=>c.plans.filter(s=>s<=step).length-1;
  const nodeX=i=>680*(i+.5)/c.plans.length;
  const colX=i=>680*(i+.5)/count;
  const focus=i=>{
    for(const el of $$('#policy [data-group]')) {
      el.classList.toggle('lit',Number(el.dataset.group)===i);
      el.classList.toggle('dim',i!==null&&Number(el.dataset.group)!==i);
    }
  };
  c.plans.forEach((step,i)=>{
    const pair=document.createElement('a');
    pair.href='#rollouts';
    pair.dataset.group=i;
    pair.className='pair';
    pair.innerHTML='<img class="scene" alt=""><img class="wrist" alt=""><i></i>';
    for(const img of pair.querySelectorAll('img')) img.src='frames/'+c.id+'-'+step+'.jpg';
    pair.onfocus=()=>focus(i);
    pair.onblur=()=>focus(null);
    pair.onclick=()=>{showClip(example);seek(step,true)};
    $('#observations').append(pair);
  });
  for(const name of axes){
    const axis=document.createElement('span');
    axis.textContent=name;
    $('#rows').append(axis);
  }
  const fan=$('#fan');
  c.actions.forEach((row,i)=>{
    const g=group(i*4);
    const line=document.createElementNS('http://www.w3.org/2000/svg','path');
    const x=nodeX(g), end=colX(i);
    line.setAttribute('d','M'+x+' 0 C'+x+' 52 '+end+' 43 '+end+' 97');
    line.dataset.group=g;
    fan.append(line);
    const col=document.createElement('div');
    col.dataset.group=g;
    row.forEach((n,j)=>{
      const cell=document.createElement('i');
      if(n) {
        cell.style.background=n<0?'#303f50':'#ff581d';
        cell.style.opacity=0.36+0.64*Math.abs(n)/(j===6?1:4);
      }
      col.append(cell);
    });
    $('#codes').append(col);
  });
  const art=$('.traceArt');
  art.onpointerover=event=>{
    const target=event.target.closest('[data-group]');
    focus(target?Number(target.dataset.group):null);
  };
  art.onpointerleave=()=>focus(null);
}
drawTrace(clips[example]);

function plotPlan(c,index) {
  currentPlan=index;
  $('#translation').textContent=original?'切换译文':'查看原文';
  $('#translation').setAttribute('aria-pressed',String(original));
  const translated=zh&&!original;
  $('#planCount').textContent=(index+1)+' / '+c.plans.length+(translated?' · 译文':'');
  $('#thought').lang=translated?'zh-CN':'en';
  $('#thought').textContent=c.reasoning[index][translated?1:0];
}
function plotAction(c,index) {
  currentTick=index;
  const a=c.actions[index], overridden=c.overrides.includes(index*4);
  $('#actionSource').textContent=overridden?t('External override','外部干预'):t('Policy · 5 Hz','模型输出 · 5 Hz');
  meters.forEach(({bar,value},i)=>{
    value.textContent=signed(a[i]);
    bar.style.width=(Math.abs(a[i])*12.5)+'%';
    bar.style.left=(50+Math.min(0,a[i]*12.5))+'%';
  });
  $('#gripCmd').textContent=[t('Open','张开'),t('Hold','保持'),t('Close','闭合')][a[6]+1];
  $('#command').textContent=a.map((n,i)=>n?axes[i]+signed(n):'').filter(Boolean).join(' ')||'0';
}
function paintInspector(c,step) {
  if ($('#details').hidden) return;
  const index=Math.min(c.actions.length-1,Math.floor(step/4));
  const plan=c.plans.filter(start=>start<=step).length-1;
  if(plan!==currentPlan) plotPlan(c,plan);
  if(index!==currentTick) {
    plotAction(c,index);
    $('#reasonLabel').textContent=c.overrides.includes(index*4)?t('Last plan','上一条规划'):t('Reasoning','模型推理');
  }
}
$('#translation').onclick=()=>{
  original=!original;
  plotPlan(clip(),currentPlan);
};
$('#inspect').onclick=()=>{
  const panel=$('#details');
  panel.hidden=!panel.hidden;
  $('#inspect').setAttribute('aria-expanded',String(!panel.hidden));
  paintTime();
};

function paintTime(){
  const c=clip();
  const duration=Number.isFinite(video.duration)?video.duration:(c.steps+1)/c.fps;
  const time=video.ended?duration:Math.min(video.currentTime,duration);
  $('#duration').textContent=time.toFixed(2)+' / '+duration.toFixed(2);
  $('#track').style.setProperty('--time',(100*time/duration)+'%');
  $('#seek').max=duration;
  $('#seek').value=time;
  $('#seek').setAttribute('aria-valuetext',time.toFixed(2)+t(' seconds',' 秒'));
  paintInspector(c,simStep());
}
function tick(){
  paintTime();
  if(!video.paused&&!video.ended) frameRequest=requestAnimationFrame(tick);
}
function paintState(){
  const playing=!video.paused&&!video.ended;
  $('#player').classList.toggle('playing', playing);
  $('#toggle use').setAttribute('href',playing?'#pause':'#play');
  $('#toggle').setAttribute('aria-label',playing?t('Pause','暂停'):t('Play','播放'));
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
    video.currentTime=Math.min(video.duration,step/c.fps);
    paintTime();
  };
  if (video.readyState>0) set();
  else {
    video.addEventListener('loadedmetadata',set,{once:true});
    video.preload='auto';
  }
  if (resume) play();
}
function showClip(i){
  const change=active!==i;
  active=i;
  const c=clip(), info=clipInfo[c.id], path='media/'+c.id;
  if(change) {
    video.pause();
    video.poster='frames/'+c.id+'-0.jpg';
    video.src=path+'.mp4';
    video.load();
  }
  video.setAttribute('aria-label',t(...info)+t(' · Scene and wrist cameras',' · 主相机与腕部相机'));
  $('#log').href=path+'.json?v=4';
  $('#download').href=path+'.mp4';
  $('#translation').hidden=!zh;
  currentPlan=currentTick=-1;
  $('#seek').setAttribute('aria-label',t('Seek episode','拖动播放进度'));
  $$('#choices button').forEach((button,j)=>{
    const d=clips[j], item=clipInfo[d.id];
    button.setAttribute('aria-pressed',String(i===j));
    button.querySelector('span').textContent=item[zh?1:0];
    const variant=d.trigger!==null?t('Recovery','恢复'):d.yaw?'+30°':d.task.split('_')[1];
    button.querySelector('small').textContent=variant+' · '+((d.steps+1)/d.fps).toFixed(2)+' s';
    button.title=t(...item);
    if(change && i===j) {
      const strip=$('#choices'), b=button.getBoundingClientRect(), box=strip.getBoundingClientRect();
      if(b.left<box.left || b.right>box.right) strip.scrollLeft+=b.left-box.left-(box.width-b.width)/2;
    }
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
  $$('#observations a').forEach((a,i)=>{
    a.setAttribute('aria-label',t('Bowl replay from plan ','从取碗规划帧开始播放 ')+(i+1));
  });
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
$('#lang').onclick=()=>{zh=!zh;original=false;language()};
$$('#tabs button').forEach(el=>el.onclick=()=>showPlot(el.dataset.key));
$('#related').onclick=()=>{
  showClip(clips.findIndex(c=>c.id===plots[plot].clip));
  seek(clip().trigger===null?0:clip().trigger-clip().fps,true);
};
$('#watch').onclick=()=>{if(video.paused) play()};
$('#example').onclick=()=>{showClip(example);seek(0,true)};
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
$('#seek').oninput=e=>seek(Number(e.target.value)*clip().fps);
video.addEventListener('loadeddata',()=>video.removeAttribute('poster'));
['play','pause','ended','loadedmetadata','seeked'].forEach(ev=>video.addEventListener(ev,paintState));
language();
video.controls=false;
