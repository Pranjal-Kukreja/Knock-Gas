/* Knock analysis DSP, carried over from the Knock Recorder (same maths, so the app and the dataset exports agree). */
function nextPow2(n){let p=1;while(p<n)p<<=1;return p;}
function dB(x){return 20*Math.log10(Math.max(x,1e-12));}
function fft(re,im){
  const n=re.length;
  for(let i=1,j=0;i<n;i++){let bit=n>>1;for(;j&bit;bit>>=1)j^=bit;j^=bit;if(i<j){let t=re[i];re[i]=re[j];re[j]=t;t=im[i];im[i]=im[j];im[j]=t;}}
  for(let len=2;len<=n;len<<=1){
    const ang=-2*Math.PI/len,wr=Math.cos(ang),wi=Math.sin(ang),h=len>>1;
    for(let i=0;i<n;i+=len){
      let cr=1,ci=0;
      for(let k=0;k<h;k++){
        const a=i+k,b=a+h;
        const xr=re[b]*cr-im[b]*ci,xi=re[b]*ci+im[b]*cr;
        re[b]=re[a]-xr;im[b]=im[a]-xi;re[a]+=xr;im[a]+=xi;
        const t=cr*wr-ci*wi;ci=cr*wi+ci*wr;cr=t;
      }
    }
  }
}
function spectrum(x,start,len,fs,nfft){
  const re=new Float64Array(nfft),im=new Float64Array(nfft);
  const L=Math.min(len,x.length-start);let ws=0;
  for(let i=0;i<L;i++){const w=0.5-0.5*Math.cos(2*Math.PI*i/(L-1));re[i]=x[start+i]*w;ws+=w;}
  fft(re,im);
  const half=nfft>>1,mag=new Float64Array(half);
  for(let k=0;k<half;k++)mag[k]=Math.hypot(re[k],im[k])/ws*2;
  return{mag,binHz:fs/nfft};
}
function findPeaks(mag,binHz,fmin,fmax,count,minSepHz){
  const k0=Math.max(2,Math.floor(fmin/binHz)),k1=Math.min(mag.length-2,Math.ceil(fmax/binHz));
  const cand=[];
  for(let k=k0;k<=k1;k++)if(mag[k]>mag[k-1]&&mag[k]>=mag[k+1])cand.push(k);
  cand.sort((a,b)=>mag[b]-mag[a]);
  const out=[];
  for(const k of cand){
    const f0=k*binHz;
    if(out.some(p=>Math.abs(p.f-f0)<minSepHz))continue;
    const a=Math.log(mag[k-1]+1e-15),b=Math.log(mag[k]+1e-15),c=Math.log(mag[k+1]+1e-15);
    const d=0.5*(a-c)/(a-2*b+c);
    const dl=isFinite(d)?Math.max(-0.5,Math.min(0.5,d)):0;
    out.push({f:(k+dl)*binHz,db:dB(mag[k])});
    if(out.length>=count)break;
  }
  return out;
}
function biquad(x,type,f0,Q,fs){
  const w=2*Math.PI*f0/fs,c=Math.cos(w),s=Math.sin(w),al=s/(2*Q);
  let b0,b1,b2;const a0=1+al;let a1=-2*c,a2=1-al;
  if(type==='bp'){b0=al;b1=0;b2=-al;}else{b0=(1+c)/2;b1=-(1+c);b2=(1+c)/2;}
  b0/=a0;b1/=a0;b2/=a0;a1/=a0;a2/=a0;
  const y=new Float32Array(x.length);let x1=0,x2=0,y1=0,y2=0;
  for(let i=0;i<x.length;i++){const xi=x[i];const yi=b0*xi+b1*x1+b2*x2-a1*y1-a2*y2;y[i]=yi;x2=x1;x1=xi;y2=y1;y1=yi;}
  return y;
}
function frames(x,start,end,fl,kind){
  const out=[];
  for(let i=start;i+fl<=end;i+=fl){let s=0,m=0;for(let j=i;j<i+fl;j++){const v=x[j];s+=v*v;const a=v<0?-v:v;if(a>m)m=a;}out.push(kind==='peak'?m:Math.sqrt(s/fl));}
  return out;
}
function quantile(a,q){const b=Array.from(a).sort((p,r)=>p-r);if(!b.length)return NaN;return b[Math.min(b.length-1,Math.max(0,Math.floor(q*b.length)))];}
function median(a){return quantile(a,0.5);}
function linfit(xs,ys){
  const n=xs.length;let sx=0,sy=0,sxx=0,sxy=0;
  for(let i=0;i<n;i++){sx+=xs[i];sy+=ys[i];sxx+=xs[i]*xs[i];sxy+=xs[i]*ys[i];}
  const den=n*sxx-sx*sx;if(!den)return{slope:NaN,icpt:NaN};
  const slope=(n*sxy-sx*sy)/den;return{slope,icpt:(sy-slope*sx)/n};
}
function judge(r,o){
  if(r.clipped||r.peakDb>o.hiDb)return{verdict:'loud',title:'TOO LOUD',sub:r.clipped?'The recording clipped. Tap lighter.':'Tap a little lighter.'};
  if(r.dbl)return{verdict:'double',title:'DOUBLE HIT',sub:'Tap once and lift the striker straight away.'};
  if(r.peakDb<o.loDb||r.snrDb<o.minSnr)return{verdict:'soft',title:'TOO SOFT',sub:'Tap a little harder, or reduce room noise.'};
  if(r.ringMs<o.minRingMs)return{verdict:'short',title:'RING CUT SHORT',sub:'Do not press or rest the striker. Tap and lift off. Keep your hand off the cylinder.'};
  if(!isFinite(r.f1))return{verdict:'nopitch',title:'NO CLEAR PITCH',sub:'Move the phone closer to the wall or try another spot.'};
  return{verdict:'good',title:'GOOD KNOCK',sub:''};
}
function analyzeKnock(x,fs,env,o){
  const N=x.length;let peak=0,pi=0,clip=0;
  for(let i=0;i<N;i++){const a=Math.abs(x[i]);if(a>peak){peak=a;pi=i;}if(a>=0.985)clip++;}
  let on=-1;for(let i=0;i<N;i++){if(Math.abs(x[i])>=env.trigLin){on=i;break;}}
  if(on<0)on=pi;
  const r={peakDb:dB(peak),clipCount:clip,clipped:clip>0,onset:on,f1:NaN,f1db:NaN,f2:NaN,f3:NaN,snrDb:NaN,ringMs:NaN,decayDbps:NaN,dbl:false};
  const sn=Math.min(N,on+Math.round(0.1*fs));let ss=0;
  for(let i=on;i<sn;i++)ss+=x[i]*x[i];
  r.snrDb=dB(Math.sqrt(ss/Math.max(1,sn-on)))-env.noiseRmsDb;
  const s0=on+Math.round(0.015*fs),len=Math.min(Math.round(0.5*fs),N-s0);
  if(len>=Math.round(0.1*fs)){
    const sp=spectrum(x,s0,len,fs,nextPow2(len*2));
    const pk=findPeaks(sp.mag,sp.binHz,o.fmin,Math.min(o.fmax,fs/2-100),3,60);
    if(pk.length){r.f1=pk[0].f;r.f1db=pk[0].db;
      if(pk[1]&&pk[1].db>pk[0].db-30)r.f2=pk[1].f;
      if(pk[2]&&pk[2].db>pk[0].db-30)r.f3=pk[2].f;}
  }
  const fl=Math.max(1,Math.round(0.005*fs));
  const e=frames(x,on,N,fl,'rms');
  if(e.length>10){
    let pe=0,pk=0;for(let i=0;i<Math.min(10,e.length);i++)if(e[i]>pe){pe=e[i];pk=i;}
    const lvl=Math.max(pe*0.0316,Math.pow(10,env.noiseRmsDb/20)*2);
    let idx=e.length;for(let i=pk+1;i<e.length;i++){if(e[i]<lvl){idx=i;break;}}
    r.ringMs=idx*fl/fs*1000;
  }
  if(isFinite(r.f1)){
    const bp=biquad(x.subarray(on),'bp',r.f1,12,fs);
    const fl2=Math.max(1,Math.round(0.01*fs)),tf=fl2/fs;
    const e2=frames(bp,0,bp.length,fl2,'rms').map(dB);
    if(e2.length>8){
      let mx=-1e9,mi=0;for(let i=0;i<Math.min(6,e2.length);i++)if(e2[i]>mx){mx=e2[i];mi=i;}
      const floor=Math.max(mx-25,env.noiseRmsDb+3),xs=[],ys=[];
      for(let i=mi;i<e2.length;i++){if(e2[i]<floor)break;xs.push(i*tf);ys.push(e2[i]);}
      if(xs.length>=5){const f=linfit(xs,ys);if(isFinite(f.slope))r.decayDbps=-f.slope;}
    }
  }
  if(fs>=8000){
    const hp=biquad(biquad(x.subarray(on),'hp',3000,0.707,fs),'hp',3000,0.707,fs),fh=Math.max(1,Math.round(0.002*fs));
    const h=frames(hp,0,hp.length,fh,'peak');
    if(h.length>30){
      const first=Math.max(...h.slice(0,10)),floor=Math.max(median(h)*4,1e-5,0.1*first);
      let count=1;
      for(let i=12;i<h.length;i++){
        let pm=0;for(let j=i-6;j<i;j++)if(h[j]>pm)pm=h[j];
        if(h[i]>3*pm&&h[i]>floor){count++;i+=10;}
      }
      r.dbl=count>=2;
    }
  }
  Object.assign(r,judge(r,o));
  return r;
}
function detectKnocks(x,fs,o){
  const fl=Math.max(1,Math.round(0.005*fs));
  const pk=frames(x,0,x.length,fl,'peak').map(dB),rm=frames(x,0,x.length,fl,'rms').map(dB);
  if(pk.length<20)return[];
  const noisePk=quantile(pk,0.3),noiseRms=quantile(rm,0.3);
  const trigDb=Math.max(noisePk+o.trigOver,-60),trigLin=Math.pow(10,trigDb/20);
  const preN=Math.round(0.064*fs),postN=Math.round(o.capSec*fs),out=[];
  for(let i=0;i<pk.length;i++){
    if(pk[i]>trigDb){
      const s=Math.max(0,i*fl-preN),e=Math.min(x.length,s+preN+postN);
      if(e-s>0.3*fs)out.push({seg:x.slice(s,e),env:{trigLin,noiseRmsDb:noiseRms},t:s/fs});
      i+=Math.ceil(postN/fl);
    }
  }
  return out;
}
