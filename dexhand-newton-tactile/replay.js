"use strict";
const $ = id => document.getElementById(id);
const data = JSON.parse($("payload").textContent);
function unpack(str, Type = Float32Array) {
  const binary=atob(str), bytes=new Uint8Array(binary.length);
  for(let i=0;i<bytes.length;i++) bytes[i]=binary.charCodeAt(i);
  return new Type(bytes.buffer);
}
const scales={depth:0,normal:0,shear:0,contact:1};
for(const r of data.runs) {
  for(const key of ["pose","center","world","normals","depth","force","contact"])
    r[key]=unpack(r[key],key==="contact"?Uint8Array:Float32Array);
  const n=r.moduleId.length;
  r.counts=r.time.map((_,f)=>r.contact.subarray(f*n,(f+1)*n).reduce((a,b)=>a+b,0));
  for(let i=0;i<r.depth.length;i++) {
    scales.depth=Math.max(scales.depth,r.depth[i]);
    scales.normal=Math.max(scales.normal,-r.force[3*i+2]);
    scales.shear=Math.max(scales.shear,Math.hypot(r.force[3*i],r.force[3*i+1]));
  }
}
const stops=[[86,116,124],[53,197,180],[255,208,96],[255,102,63]];
const palette=Array.from({length:256},(_,i)=>{
  const v=i/85,j=Math.min(2,Math.floor(v)),w=v-j;
  return stops[j].map((x,k)=>Math.round((1-w)*x+w*stops[j+1][k]));
});
const cssColors=palette.map(c=>"rgb("+c.join(",")+")");
let run,frame=0,pinned=null,selected=0,playing=false,wallStart=0,simStart=0;
let points2d=[],chartRect,stage3d,needsRender=true,manual=null;
function contactAt(i) {return manual?manual.contact[i%manual.contact.length]:run.contact[i];}
function depthAt(i) {return manual?manual.depth[i%manual.depth.length]:run.depth[i];}
function limit(key) {return manual&&key==="depth"?Math.max(scales.depth,manual.peak):scales[key];}
function value(i,key) {
  if(key==="contact")return contactAt(i);
  if(key==="depth")return depthAt(i);
  if(key==="normal")return -run.force[3*i+2];
  return Math.hypot(run.force[3*i],run.force[3*i+1]);
}
function shade(i,key) { return Math.min(255,Math.round(255*value(i,key)/(limit(key)||1))); }

function observeSize(element, callback) {
  if (typeof ResizeObserver === "function") new ResizeObserver(callback).observe(element);
  else window.addEventListener("resize", callback);
}
function makeStage() {
  const stage=$("stage");
  const renderer = new THREE.WebGLRenderer({antialias:true,alpha:true});
  renderer.setPixelRatio(Math.min(2,devicePixelRatio||1));stage.prepend(renderer.domElement);
  const scene=new THREE.Scene(),camera=new THREE.PerspectiveCamera(34,1,.004,3);
  camera.up.set(0,0,1);
  const controls=new THREE.TrackballControls(camera,renderer.domElement);
  controls.staticMoving=true;controls.rotateSpeed=2.5;controls.minDistance=.13;controls.maxDistance=1.3;
  controls.addEventListener("change",()=>{needsRender=true;});
  const sky=new THREE.HemisphereLight(0xf3fffe,0x5b7076,.82);
  sky.position.set(0,0,1);scene.add(sky);
  for(const [pos,intensity] of [[[.5,-.5,.8],.95],[[-.4,.25,.5],.7]]) {
    const light=new THREE.DirectionalLight(0xffffff,intensity);light.position.set(...pos);scene.add(light);
  }
  const metal=new THREE.MeshPhongMaterial({color:0x74878d,specular:0x33444a,shininess:36});
  const cuff=new THREE.MeshPhongMaterial({color:0x42565b,specular:0x35454c,shininess:26});
  const links=data.meshes.map(m=>{
    const geo=new THREE.BufferGeometry();
    geo.setAttribute("position",new THREE.BufferAttribute(unpack(m.vertices),3));
    geo.setIndex(new THREE.BufferAttribute(unpack(m.faces,Uint16Array),1));geo.computeVertexNormals();
    const obj=new THREE.Mesh(geo,m.link==="base_link"?cuff:metal);
    obj.matrixAutoUpdate=false;scene.add(obj);return obj;
  });
  const ball=new THREE.Group();scene.add(ball);
  ball.add(new THREE.Mesh(new THREE.SphereGeometry(1,48,32),
    new THREE.MeshBasicMaterial({color:0x34c4b5,transparent:true,opacity:.40,depthWrite:false})));
  const ringMat=new THREE.LineBasicMaterial({color:0x87f1e9,transparent:true,opacity:.74,depthWrite:false});
  for(const plane of ["xy","xz","yz"]) {
    const pts=Array.from({length:96},(_,i)=>{
      const a=i*Math.PI/48,x=Math.cos(a),y=Math.sin(a);
      return new THREE.Vector3(...(plane==="xy"?[x,y,0]:plane==="xz"?[x,0,y]:[0,x,y]));
    });
    ball.add(new THREE.LineLoop(new THREE.BufferGeometry().setFromPoints(pts),ringMat));
  }
  const geom=new THREE.BufferGeometry();
  const pointMaterial=new THREE.ShaderMaterial({
    vertexShader:"attribute vec3 rgb; attribute float diameter; uniform float ratio; varying vec3 c; void main(){c=rgb;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);gl_PointSize=diameter*ratio;}",
    fragmentShader:"varying vec3 c; void main(){float r=length(gl_PointCoord-.5)*2.;if(r>.99)discard;gl_FragColor=vec4(c,1.-smoothstep(.80,1.,r));}",
    uniforms:{ratio:{value:renderer.getPixelRatio()}},transparent:true,depthTest:false,depthWrite:false
  });
  const dots=new THREE.Points(geom,pointMaterial);dots.frustumCulled=false;dots.renderOrder=3;scene.add(dots);
  function reset() {
    controls.target.set(.012,.018,.268);camera.position.set(.385,-.146,.350);
    camera.up.set(0,0,1);camera.lookAt(controls.target);controls.update();needsRender=true;
  }
  reset();
  function resize() {
    const w=stage.clientWidth,h=stage.clientHeight;
    camera.aspect=w/h;camera.updateProjectionMatrix();renderer.setSize(w,h,false);
    controls.handleResize();needsRender=true;
  }
  observeSize(stage,resize);resize();
  function setRun(n) {
    for(const [name,size] of [["position",3],["rgb",3],["diameter",1]])
      geom.setAttribute(name,new THREE.BufferAttribute(new Float32Array(n*size),size));
  }
  function update() {
    const n=run.moduleId.length,key=$("mode").value,start=frame*n;
    links.forEach((obj,j)=>{obj.matrix.fromArray(run.pose,16*(frame*links.length+j));obj.matrixWorldNeedsUpdate=true;});
    ball.scale.setScalar(run.radius);if(manual)ball.position.fromArray(manual.center);else ball.position.fromArray(run.center,frame*3);ball.visible=$("showBall").checked;
    const pos=geom.attributes.position,colors=geom.attributes.rgb,sizes=geom.attributes.diameter;
    pos.array.set(run.world.subarray(start*3,(start+n)*3));
    for(let j=0;j<n;j++) {
      const i=start+j,on=contactAt(i),rgb=palette[shade(i,key)];
      colors.setXYZ(j,rgb[0]/255,rgb[1]/255,rgb[2]/255);
      sizes.setX(j,on?10:value(i,key)>0?5.3:3.6);
      if(!on&&!$("idle").checked)pos.setXYZ(j,100,100,100);
    }
    pos.needsUpdate=true;colors.needsUpdate=true;sizes.needsUpdate=true;needsRender=true;
  }
  return {setRun,update,reset,draw(){controls.update();if(needsRender){renderer.render(scene,camera);needsRender=false;}}};
}
function context(id) {
  const canvas=$(id),width=canvas.clientWidth,height=canvas.clientHeight,ratio=Math.min(2,devicePixelRatio||1);
  if(canvas.width!==Math.round(width*ratio)||canvas.height!==Math.round(height*ratio)) {
    canvas.width=Math.round(width*ratio);canvas.height=Math.round(height*ratio);
  }
  const ctx=canvas.getContext("2d");ctx.setTransform(ratio,0,0,ratio,0,0);ctx.clearRect(0,0,width,height);
  return {ctx,width,height};
}
function atlas() {
  const {ctx,width,height}=context("atlas"),key=$("mode").value;
  const xs=run.atlas.map(p=>p[0]),ys=run.atlas.map(p=>p[1]);
  const left=Math.min(...xs),right=Math.max(...xs),low=Math.min(...ys),high=Math.max(...ys);
  const scale=Math.min((width-42)/(right-left||1),(height-43)/(high-low||1)),n=run.moduleId.length;
  points2d=run.atlas.map(([x,y])=>[width/2+(x-(left+right)/2)*scale,height/2+5-(y-(low+high)/2)*scale]);
  for(let j=0;j<n;j++) {
    const [x,y]=points2d[j],i=frame*n+j;
    ctx.beginPath();ctx.arc(x,y,contactAt(i)?4.1:2.35,0,Math.PI*2);
    ctx.fillStyle=cssColors[shade(i,key)];ctx.fill();
  }
  ctx.textAlign="center";ctx.font="11px system-ui";ctx.fillStyle="#647c7e";
  for(const [code,label] of Object.entries({TT1:"拇",FT1:"食",MT1:"中",RT1:"环",LT1:"小"})) {
    const id=run.modules.indexOf(code),pts=points2d.filter((_,j)=>run.moduleId[j]===id);
    if(pts.length)ctx.fillText(label,pts.reduce((s,p)=>s+p[0],0)/pts.length,Math.min(...pts.map(p=>p[1]))-6);
  }
  const [x,y]=points2d[selected];ctx.strokeStyle="#152f37";ctx.lineWidth=1.6;ctx.beginPath();ctx.arc(x,y,7,0,2*Math.PI);ctx.stroke();
}
function drawHistory() {
  const {ctx,width:w,height:h}=context("history");
  const pad=8,top=7,bottom=h-5,x=i=>pad+(w-2*pad)*(run.time[i]-run.time[0])/(run.time[run.time.length-1]-run.time[0]||1);
  const max=run.counts.reduce((a,b)=>Math.max(a,b),1),y=c=>bottom-(bottom-top)*c/max;
  ctx.beginPath();ctx.moveTo(pad,bottom);
  run.counts.forEach((c,i)=>{if(i)ctx.lineTo(x(i),y(run.counts[i-1]));ctx.lineTo(x(i),y(c));});
  ctx.strokeStyle="#007d77";ctx.lineWidth=1.8;ctx.stroke();ctx.lineTo(x(run.time.length-1),bottom);ctx.closePath();ctx.fillStyle="#007d7719";ctx.fill();
  ctx.beginPath();ctx.moveTo(x(frame),top);ctx.lineTo(x(frame),bottom);ctx.strokeStyle="#dd632f";ctx.stroke();
  ctx.fillStyle="#dd632f";ctx.beginPath();ctx.arc(x(frame),y(run.counts[frame]),3.5,0,Math.PI*2);ctx.fill();
  chartRect=[pad,w-pad];
}
function draw() {
  if(!run)return;
  const n=run.moduleId.length,key=$("mode").value,base=frame*n;
  let best=0,deepest=0;
  for(let j=0;j<n;j++) {
    if(value(base+j,key)>value(base+best,key))best=j;
    deepest=Math.max(deepest,depthAt(base+j));
  }
  selected=pinned===null?best:pinned;
  const i=base+selected,f=i*3;
  $("active").textContent=manual?manual.count:run.counts[frame];$("peak").textContent=deepest.toFixed(3);
  $("clock").textContent=run.time[frame].toFixed(2)+" / "+run.time[run.time.length-1].toFixed(2)+" s";
  $("framenum").textContent="第 "+(frame+1)+" / "+run.time.length+" 帧";$("frame").value=frame;
  $("selection").textContent=(pinned===null?"自动选点":"固定选点")+" · "+run.modules[run.moduleId[selected]]+" #"+selected+(contactAt(i)?" · 已触发":" · 未触发");
  $("values").textContent=manual?"几何试触 · 压入 "+depthAt(i).toFixed(3)+" mm":
    depthAt(i).toFixed(3)+" mm　 F(u,v,n) = ("+Array.from(run.force.subarray(f,f+3),v=>v.toFixed(3)).join(", ")+") N";
  $("low").textContent=key==="contact"?"未触发":"0";
  $("high").textContent=key==="contact"?"已触发":limit(key).toFixed(key==="depth"?2:3)+(key==="depth"?" mm":" N");
  $("ramp").style.background=key==="contact"?"linear-gradient(90deg,#56747c 50%,#ff663f 50%)":"";
  atlas();if(!manual)drawHistory();if(stage3d)stage3d.update();
}
function setPlaying(on) {
  playing=on;wallStart=performance.now();simStart=run.time[frame];
  $("play").textContent=on?"暂停":frame===run.time.length-1?"重播":"播放";
}
function seek(i) {frame=Math.max(0,Math.min(run.time.length-1,i));setPlaying(false);draw();}
function indexAt(t) {
  let a=0,b=run.time.length;
  while(a<b){const m=(a+b)>>1;if(run.time[m]<=t)a=m+1;else b=m;}
  return Math.max(0,a-1);
}
function choose(index,autoplay) {
  if(manual){$("probePanel").open=false;toggleProbe(false);}
  run=data.runs[index];frame=0;pinned=null;$("frame").max=run.time.length-1;
  $("meta").textContent="Newton "+run.newton+"  /  "+run.fps+" Hz  /  "+run.moduleId.length+" 个触点";
  Array.from($("scenes").children).forEach((b,j)=>b.setAttribute("aria-pressed",String(j===index)));
  const first=run.counts.findIndex(c=>c>0);$("first").disabled=first<0;$("first").onclick=()=>seek(first);
  if(stage3d)stage3d.setRun(run.moduleId.length);
  setPlaying(autoplay&&run.time.length>1);draw();
}
// This sandbox freezes one measured hand pose. Only geometric readouts are recomputed.
function moveProbe() {
  if(!manual)return;
  const delta=["dx","dy","dz"].map(id=>Number($(id).value));
  manual.center=delta.map((v,k)=>run.center[3*frame+k]+v*.001);
  manual.count=0;manual.peak=0;
  for(let j=0;j<manual.depth.length;j++) {
    const pos=(frame*manual.depth.length+j)*3;
    const x=run.world[pos]-manual.center[0],y=run.world[pos+1]-manual.center[1],z=run.world[pos+2]-manual.center[2];
    const dist=Math.hypot(x,y,z);
    const facing=dist<=1e-9 || x*run.normals[pos]+y*run.normals[pos+1]+z*run.normals[pos+2]<0;
    const d=facing?Math.max(0,(run.radius-dist)*1000):0;
    manual.depth[j]=d;
    if(d>=run.engage)manual.contact[j]=1;else if(d<=run.release)manual.contact[j]=0;
    manual.count+=manual.contact[j]; manual.peak=Math.max(manual.peak,d);
  }
  $("offset").textContent="Δ (X, Y, Z) = ("+delta.map(x=>x.toFixed(2)).join(", ")+") mm";
  draw();
}
function toggleProbe(on) {
  if(on===Boolean(manual))return;
  if(on) {
    setPlaying(false);
    const n=run.moduleId.length;
    manual={depth:new Float32Array(n),contact:run.contact.slice(frame*n,(frame+1)*n),mode:$("mode").value};
    for(const id of ["dx","dy","dz"])$(id).value=0;
    if(["normal","shear"].includes($("mode").value))$("mode").value="depth";
  } else {
    $("mode").value=manual.mode;manual=null;
  }
  for(const opt of $("mode").options)opt.disabled=on&&["normal","shear"].includes(opt.value);
  for(const id of ["frame","speed","play"])$(id).disabled=on;
  $("first").disabled=on||!run.counts.some(c=>c>0);
  $("history").hidden=on;
  if(on)moveProbe();else draw();
}
$("probePanel").ontoggle=()=>toggleProbe($("probePanel").open);
for(const id of ["dx","dy","dz"])$(id).oninput=moveProbe;
const autoplay=!(window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches);
data.runs.forEach((r,i)=>{
  const button=document.createElement("button");button.textContent=r.name;button.className="option";
  button.onclick=()=>choose(i,autoplay);$("scenes").appendChild(button);
});
$("play").onclick=()=>{if(!playing&&frame===run.time.length-1){frame=0;draw();}setPlaying(!playing);};
$("speed").onchange=()=>setPlaying(playing);$("frame").oninput=e=>seek(Number(e.target.value));
for(const id of ["mode","idle","showBall"])$(id).onchange=draw;
$("reset").onclick=()=>{if(stage3d)stage3d.reset();};
$("atlas").onclick=e=>{
  const r=$("atlas").getBoundingClientRect(),x=e.clientX-r.left,y=e.clientY-r.top;
  let near=null,dist=10;
  points2d.forEach(([px,py],j)=>{const d=Math.hypot(x-px,y-py);if(d<dist){dist=d;near=j;}});
  pinned=near===pinned?null:near;draw();
};
$("history").onclick=e=>{
  const x=e.clientX-$("history").getBoundingClientRect().left;
  const ratio=Math.max(0,Math.min(1,(x-chartRect[0])/(chartRect[1]-chartRect[0])));
  seek(indexAt(run.time[0]+ratio*(run.time[run.time.length-1]-run.time[0])));
};
observeSize($("atlas"),()=>{if(run){atlas();if(!manual)drawHistory();}});
choose(0,autoplay);
function startCanvasStage() {
  const old=$("stage").querySelector("canvas");
  if(old)old.remove();
  stage3d=makeCanvasStage();
  stage3d.setRun(run.moduleId.length);
  stage3d.update();
}
try {
  stage3d=makeStage();
  stage3d.setRun(run.moduleId.length);
  stage3d.update();
  stage3d.draw();
  $("stage").querySelector("canvas").addEventListener("webglcontextlost",startCanvasStage,{once:true});
} catch(error) {
  console.warn("Switching Flex2 replay to Canvas 2D",error);
  startCanvasStage();
}
$("interactive").setAttribute("aria-busy","false");
$("fallback").hidden=true;
function animate(now) {
  if(playing) {
    const t=simStart+(now-wallStart)/1000*Number($("speed").value),i=indexAt(t);
    if(i!==frame){frame=i;draw();}if(t>=run.time[run.time.length-1])setPlaying(false);
  }
  if(stage3d)stage3d.draw();requestAnimationFrame(animate);
}
requestAnimationFrame(animate);
