# Vibration Trend Classifier v9 — bounded ramp-onset refinement
#!/usr/bin/env python3
import bisect
import heapq
import json
import math
import os
import statistics
from collections import defaultdict

NO = ('no_change', None)
SHORT = ('insufficient_data', None)
MAX_BINS = 384

def med(x):
    return statistics.median(x)

def mad(x, center=None):
    if not x:
        return 0.0
    if center is None:
        center = med(x)
    return 1.4826 * med([abs(v-center) for v in x])

def runs(mask):
    i = 0
    while i < len(mask):
        j = i + 1
        while j < len(mask) and mask[j] == mask[i]:
            j += 1
        yield i, j, mask[i]
        i = j

def floor_mask(y):
    n = len(y)
    if n < 4:
        return [False]*n
    s = sorted(y)

    for k in range(max(3,n-14,math.ceil(.70*n)),n):
        gap=s[k]-s[k-1]
        if gap<.30: continue
        lo,hi=med(s[:k]),med(s[k:])
        if hi-lo<1.0: continue
        cut=(s[k]+s[k-1])/2
        mask=[v<=cut for v in y]
        rr=list(runs(mask))
        high_runs=sum(not b for _,_,b in rr)
        if (n-k>=4 and high_runs>=2) or (lo<=-10 and hi-lo>=2):
            return mask
    gaps = heapq.nlargest(8, (i for i in range(2,n) if s[i]-s[i-1]>=.15), key=lambda i: s[i]-s[i-1])
    for k in gaps:
        if k < 2 or n-k < 1 or s[k]-s[k-1] < .15:
            continue
        lo, hi = med(s[:k]), med(s[k:])
        if hi-lo < .456 or mad(s[:k], lo) > .20:
            continue
        cut = (s[k]+s[k-1])/2
        mask = [v <= cut for v in y]
        rr = list(runs(mask))
        low_runs = [(i,j) for i,j,b in rr if b and j-i >= 2]
        high_runs = [(i,j) for i,j,b in rr if not b and j-i >= 3]
        low_count=sum(mask)
        high_count=n-low_count

        if hi-lo>=1.1 and len(rr)>=7 and low_count>=3 and high_count>=2:
            return mask
        if not high_runs:
            continue
        interior = any(i > 0 and j < n for i,j in low_runs)
        recurrent = len(low_runs) >= 2 and len(rr) >= 3

        if len(high_runs) == 1 and hi-lo < 1.6:
            continue

        near_zero = lo <= -10 and hi-lo >= 2

        if not (interior or recurrent or near_zero):
            continue
        result = [False]*n
        for i,j in low_runs:
            result[i:j] = [True]*(j-i)
        if any(result):
            return mask if hi-lo>=1.1 else result
    return [False]*n

def prefix_floor(t,y,off):
    if any(off):return off
    n=len(y)

    ordered=sorted(y)
    for k in heapq.nlargest(8,range(2,n),key=lambda i:ordered[i]-ordered[i-1]):
        if ordered[k]-ordered[k-1]<.75:continue
        lo,hi=med(ordered[:k]),med(ordered[k:])
        if hi-lo<=1.0 or mad(ordered[:k],lo)>.12:continue
        mask=[v<=(ordered[k]+ordered[k-1])/2 for v in y]
        rr=list(runs(mask))
        if len(rr)!=2:continue
        ai=[i for i,b in enumerate(mask) if not b]
        if mask[-1] or k<=max(14,n//5) or t[ai[-1]]-t[ai[0]]<14:
            return mask

        if mask[0] and len(ai)>=15:
            recovery=restart_recovery(t,y,mask,[False]*n)
            if any(recovery):
                return mask

    k=bisect.bisect_right(t,t[-1]-14.)
    if k<3 or n-k<6:return off
    pre=y[:k]; post=y[k:]
    if max(post)-min(post)<.45 and min(post)-max(pre)>=.60 and med(post)-med(pre)>=1.2 and max(pre)-min(pre)>=.45:
        return [i<k for i in range(n)]

    for i in heapq.nlargest(5,range(max(3,k),n-5),key=lambda i:y[i]-y[i-1]):
        if y[i]-y[i-1]<.60:continue
        a,b=y[:i],y[i:]
        if min(b)-max(a)>=.60 and med(b)-med(a)>=1.2 and max(a)-min(a)>=.45 and mad(b)<=.10:
            return [j<i for j in range(n)]
    return off

def dense_restart(t, y, off, j, base, tol):
    end = bisect.bisect_right(t, t[j] + 21)
    k = j
    while k < end and not off[k]:
        k += 1
    if k-j <= 60:
        return j

    times, values, starts = [], [], []
    i = j
    while i < k:
        h = i+1
        boundary = t[j] + (math.floor((t[i]-t[j])*4)+1)/4
        while h < k and t[h] < boundary:
            h += 1
        times.append(t[i]); values.append(med(y[i:h])); starts.append(i)
        i = h
    if len(values) < 8:
        return j
    peak = max(range(len(values)), key=values.__getitem__)
    if times[peak]-t[j] > 4 or values[peak] < base+2*tol:
        return j
    first = next((i for i,v in enumerate(values) if v > base+tol), peak)
    if times[first]-t[j] > 1.0:
        return j
    for i in range(peak+1, len(values)-3):
        tail = values[i:i+4]
        if max(abs(v-base) for v in tail) > max(.012,.50*tol):
            continue
        decay = values[peak:i+1]
        down = sum(b<=a+.35*tol for a,b in zip(decay,decay[1:]))
        if down >= .70*(len(decay)-1) and values[peak]-values[i]>=2*tol:
            return starts[i]
        break
    return j

def restart_mask(t, y, off):
    n = len(y)
    reject = [False]*n
    for i,j,is_off in runs(off):
        if not is_off or i < 4 or j >= n-6:
            continue
        a = max(0, i-40)
        before = [y[k] for k in range(a,i) if not off[k] and not reject[k]]
        if len(before) < 4:
            continue
        base = med(before)
        tol = max(.055, 3*mad(before,base))
        dense_end = dense_restart(t,y,off,j,base,tol)
        if dense_end > j:
            reject[j:dense_end] = [True]*(dense_end-j)
            continue
        if max(y[j:min(j+3,n)]) <= base+tol:
            continue
        end = min(n, j+60)
        for k in range(j+1,end-3):
            if off[k] or t[k]-t[j] > 21:
                break
            tail = y[k:k+4]
            if any(off[k:k+4]):
                break
            if abs(med(tail)-base) > tol or max(tail)>base+2*tol:
                continue
            part = y[j:k+1]
            peak=part.index(max(part))
            if peak>3 or t[j+peak]-t[j]>4:break
            decay=part[peak:]
            down=sum(b<=a+tol*.25 for a,b in zip(decay,decay[1:]))
            if down>=.75*(len(decay)-1) and max(part)-part[-1]>=tol:
                reject[j:k] = [True]*(k-j)
            break
    return reject

def restart_recovery(t, y, off, reject):
    n = len(t)
    for i, j, is_off in runs(off):
        if not is_off or j >= n-6:
            continue
        stop = j
        limit = bisect.bisect_right(t, t[j]+28)
        while stop < limit and not off[stop]:
            stop += 1
        if stop-j < 7:
            continue

        groups = []
        a = j
        while a < stop:
            b = a+1
            key = int((t[a]-t[j])*2)
            while b < stop and int((t[b]-t[j])*2) == key:
                b += 1
            groups.append((a, med(y[a:b])))
            a = b
        if len(groups) < 7:
            continue
        ids, values = zip(*groups)
        before = [y[k] for k in range(max(0,i-40),i) if not off[k] and not reject[k]]
        known = len(before) >= 3
        if known:
            base = med(before)
            tol = max(.045, 3*mad(before,base))
        else:

            tail = values[-min(10,len(values)//2):]
            base = med(tail)
            tol = max(.045,3*mad(tail,base))
            if mad(tail,base) > .035:
                continue
        peak = max(range(len(values)),key=values.__getitem__)
        if t[ids[peak]]-t[j] > 4 or values[peak]-base < max(.10,2*tol):
            continue
        if max(values[:min(3,len(values))])-base < tol:
            continue
        for k in range(peak+2,len(values)-4):
            tail=values[k:k+5]
            if abs(med(tail)-base)>tol*.65 or mad(tail)>max(.025,tol*.60):
                continue
            decay=values[peak:k+1]
            if decay[0]-med(tail)<max(.10,2*tol):
                continue
            down=sum(b<=a+.40*tol for a,b in zip(decay,decay[1:]))
            if down<.65*(len(decay)-1):
                continue

            later=values[k:]
            if abs(med(later)-base)>tol or sum(abs(v-base)<=2*tol for v in later)<.75*len(later):
                continue
            reject[j:ids[k]]=[True]*(ids[k]-j)
            break
    return reject

def gap_onset(t, onset, off_brackets=()):
    k=bisect.bisect_right(t,onset)
    if k==0 or k==len(t) or onset<=t[k-1]:
        return onset
    left,right=t[k-1],t[k]
    if any(left<=a and b<=right for a,b in off_brackets):
        return right
    local=[b-a for a,b in zip(t[max(0,k-9):min(len(t),k+9)],t[max(0,k-9)+1:min(len(t),k+9)]) if b>a and (a,b)!=(left,right)]
    if local and right-left>max(8.,4*med(local)):
        return right
    return onset

def suppress_glitches(y):
    n = len(y)
    if n < 7:
        return y[:]
    out = y[:]
    i = 3
    while i < n-3:
        before = y[i-3:i]
        a = med(before)

        if abs(y[i]-a)<=.062999999999:
            i+=1
            continue
        replaced = False
        for size in (2,1):
            j = i+size
            if j+3 > n:
                continue
            after = y[j:j+3]
            b = med(after)
            if abs(y[i]-b)<=.062999999999 or (y[i]-a)*(y[i]-b)<=0:
                continue
            if size==2 and (abs(y[i+1]-a)<=.062999999999 or (y[i+1]-a)*(y[i]-a)<=0):
                continue
            tol = max(.09, 4*mad(before+after))
            if abs(a-b) > tol*.6:
                continue
            mid = (a+b)/2
            segment = y[i:j]
            if (all(v>mid+tol for v in segment) or
                    all(v<mid-tol for v in segment)):
                out[i:j] = [mid]*size
                i = j
                replaced = True
                break
        if not replaced:
            i += 1

    if n >= 6:
        for i, neighbors in ((0,y[1:6]), (n-1,y[-6:-1])):
            a = med(neighbors)
            near=neighbors[:2] if i==0 else neighbors[-2:]
            if abs(y[i]-a) > max(.12,5*mad(neighbors,a)) and all(abs(y[i]-v)>max(.12,3*mad(neighbors,a)) for v in near):
                out[i] = a
    return out

def rolling_states(state):

    n=len(state);out=[]
    for i in range(n):
        a=state[max(0,i-2):min(n,i+3)]
        out.append(max(a,key=a.count))
    return out

def sorted_median(s,lo,hi):
    mid=(lo+hi)//2
    return s[mid] if (hi-lo)%2 else (s[mid-1]+s[mid])/2

def recurring_levels(t,y):
    n=len(y)
    if n<24:
        return y,False
    s=sorted(y)
    candidates=heapq.nlargest(6,(i for i in range(max(4,n//20),min(n-4,n-n//20))
                                  if s[i]-s[i-1]>=.025), key=lambda i:s[i]-s[i-1])

    cuts=[i for i in candidates if s[i]-s[i-1]>=.075]
    middle=(t[0]+t[-1])/2

    partial_cuts=[i for i in candidates if s[i]-s[i-1]>=.025]
    for count in range(min(3,len(partial_cuts)),1,-1):
        ix=[0]+sorted(partial_cuts[:count])+[n]
        clusters=[s[i:j] for i,j in zip(ix,ix[1:])]
        centers=[med(c) for c in clusters]
        if any(len(c)<4 for c in clusters):continue
        if any(b-a<max(.075,3*max(mad(c,a),mad(d,b)))
               for a,b,c,d in zip(centers,centers[1:],clusters,clusters[1:])):continue
        thresholds=[(s[i-1]+s[i])/2 for i in ix[1:-1]]
        state=[bisect.bisect_right(thresholds,v) for v in y]
        last=len(centers)-1
        first=state.index(last)
        if first<max(20,n//2) or n-first<6:continue
        if sum(m==last for m in state[first:])<.9*(n-first):continue
        hist=[(i,j,m) for i,j,m in runs(rolling_states(state[:first])) if j-i>=3]
        if any(sum(m==q for i,j,m in hist)<2 for q in range(last)):continue
        if sum(a[2]!=b[2] for a,b in zip(hist,hist[1:]))<3:continue
        return [v-centers[min(m,last-1)]+centers[0] for v,m in zip(y,state)],True
    for count in range(min(3,len(cuts)),0,-1):
        ix=[0]+sorted(cuts[:count])+[n]
        clusters=[s[i:j] for i,j in zip(ix,ix[1:])]
        if any(len(c)<max(4,n//20) for c in clusters):
            continue
        centers=[med(c) for c in clusters]
        if any(b-a<max(.12,4*max(mad(c,a),mad(d,b)))
               for a,b,c,d in zip(centers,centers[1:],clusters,clusters[1:])):
            continue
        thresholds=[(s[i-1]+s[i])/2 for i in ix[1:-1]]
        state=[bisect.bisect_right(thresholds,v) for v in y]
        rr=[(i,j,m) for i,j,m in runs(state) if j-i>=3]

        rr=[(i,j,m) for i,j,m in runs(rolling_states(state)) if j-i>=max(3,n//50)]
        if len([1 for a,b in zip(rr,rr[1:]) if a[2]!=b[2]])<3:continue
        if not all(sum(m==q for i,j,m in rr)>=2 and
                   any(m==q and t[i]<middle for i,j,m in rr) and
                   any(m==q and t[j-1]>=middle for i,j,m in rr)
                   for q in range(len(centers))):
            continue
        return [v-centers[m]+centers[0] for v,m in zip(y,state)],True

    a,b=s[n//4],s[3*n//4]
    for _ in range(8):
        cut=(a+b)/2; k=bisect.bisect_right(s,cut)
        if k<max(4,n//12) or n-k<max(4,n//12): break
        a,b=sorted_median(s,0,k),sorted_median(s,k,n)
    else:
        d=b-a
        if d>=max(.10,3.6*max(mad(s[:k],a),mad(s[k:],b))):
            state=[v>=(a+b)/2 for v in y]
            rr=[(i,j,m) for i,j,m in runs(rolling_states(state)) if j-i>=max(3,n//40)]
            if len([1 for a,b in zip(rr,rr[1:]) if a[2]!=b[2]])>=4 and sum(j-i for i,j,m in rr)>=.75*n and all(sum(m==q for i,j,m in rr)>=3 and
                   any(m==q and t[i]<middle for i,j,m in rr) and
                   any(m==q and t[j-1]>=middle for i,j,m in rr) for q in (False,True)):
                return [v-d*m for v,m in zip(y,state)],True
    return y,False

def harmonic_fit(t, y, period):

    n=len(t)
    if n<24:return None
    mt,my=sum(t)/n,sum(y)/n
    slope=sum((x-mt)*(v-my) for x,v in zip(t,y))/max(1e-12,sum((x-mt)**2 for x in t))
    r=[v-my-slope*(x-mt) for x,v in zip(t,y)]
    lim=max(.025,3*mad(r))
    r=[min(lim,max(-lim,v)) for v in r]
    w=2*math.pi/period
    c=[math.cos(w*x) for x in t]; a=[math.sin(w*x) for x in t]
    mc,ma=sum(c)/n,sum(a)/n
    c=[v-mc for v in c];a=[v-ma for v in a]
    cc,aa,ca=sum(v*v for v in c),sum(v*v for v in a),sum(u*v for u,v in zip(c,a))
    cr,ar=sum(u*v for u,v in zip(c,r)),sum(u*v for u,v in zip(a,r))
    det=cc*aa-ca*ca
    if det<.02*n*n:return None
    u,v=(aa*cr-ca*ar)/det,(cc*ar-ca*cr)/det

    if u*cr+v*ar<.20*sum(x*x for x in r):return None
    return u,v

def harmonic_adjust(t,y,period):
    h=bisect.bisect_left(t,(t[0]+t[-1])/2)
    a=harmonic_fit(t[:h],y[:h],period);b=harmonic_fit(t[h:],y[h:],period)
    if not a or not b:return y
    r,s=math.hypot(*a),math.hypot(*b)
    if min(r,s)<.035 or not .65<=r/s<=1.55:return y
    if sum(u*v for u,v in zip(a,b))<.85*r*s:return y
    u,v=(a[0]+b[0])/2,(a[1]+b[1])/2
    w=2*math.pi/period
    return [z-u*math.cos(w*x)-v*math.sin(w*x) for x,z in zip(t,y)]

def local_harmonic(t, y, period):

    n=len(t)
    if n<24:return None
    w=2*math.pi/period
    c=[math.cos(w*x) for x in t]; a=[math.sin(w*x) for x in t]
    cr=ar=cc=aa=ca=rr=0.
    blocks=max(1,min(5,n//15))
    for k in range(blocks):
        l,h=k*n//blocks,(k+1)*n//blocks
        tt=t[l:h];m=len(tt);mt=sum(tt)/m
        xx=[x-mt for x in tt];ss=max(1e-12,sum(x*x for x in xx))
        def residual(v):
            avg=sum(v)/m;sl=sum(x*(z-avg) for x,z in zip(xx,v))/ss
            return [z-avg-sl*x for x,z in zip(xx,v)]
        r=residual(y[l:h]);u=residual(c[l:h]);v=residual(a[l:h])
        lim=max(.04,4*mad(r));r=[max(-lim,min(lim,z)) for z in r]
        for z,b,d in zip(r,u,v):
            cr+=z*b;ar+=z*d;cc+=b*b;aa+=d*d;ca+=b*d;rr+=z*z
    det=cc*aa-ca*ca
    if det<.012*n*n:return None
    u,v=(aa*cr-ca*ar)/det,(cc*ar-ca*cr)/det
    if u*cr+v*ar<.32*rr:return None
    return u,v

def sparse_cycle(t,y):

    if not 48<=len(t)<=1800:return y
    out=y
    mid=bisect.bisect_left(t,(t[0]+t[-1])/2)
    for period in (1.,7.):
        if t[-1]-t[0]<6*period:continue
        a=local_harmonic(t[:mid],out[:mid],period)
        b=local_harmonic(t[mid:],out[mid:],period)
        if a is None or b is None:continue
        r,z=math.hypot(*a),math.hypot(*b)
        if min(r,z)<.04 or not .60<=r/z<=1.67:continue
        if sum(u*v for u,v in zip(a,b))<.90*r*z:continue
        f=local_harmonic(t,out,period)
        if f is None:continue
        w=2*math.pi/period
        candidate=[v-f[0]*math.cos(w*x)-f[1]*math.sin(w*x) for x,v in zip(t,out)]
        if noise_scale(candidate)<.65*noise_scale(out):out=candidate
    return out

def seasonal_adjust(t,y):
    n=len(y)
    if n<48:
        return y
    out=y[:]
    for period in (1.0,7.0):
        if t[-1]-t[0]<6*period:
            continue
        cycles=defaultdict(list)
        for i,x in enumerate(t):
            cycles[int(math.floor(x/period))].append(i)
        phase=[[],[],[],[],[],[],[],[]]
        half=[[],[],[],[],[],[],[],[]]
        middle=(t[0]+t[-1])/2
        usable=0
        for ids in cycles.values():
            p=defaultdict(list)
            for i in ids:
                p[min(7,int((t[i]%period)*8/period))].append(out[i])
            if len(p)<5:
                continue
            level=med([med(v) for v in p.values()]); usable+=1
            for k,v in p.items():
                r=med(v)-level
                (phase if t[ids[0]]<middle else half)[k].append(r)
        if usable<6 or any(len(a)<3 or len(b)<3 for a,b in zip(phase,half)):
            out=harmonic_adjust(t,out,period)
            continue
        a=[med(v) for v in phase]; b=[med(v) for v in half]
        amp=max(a)-min(a)
        if amp<.035 or max(abs(x-z) for x,z in zip(a,b))>max(.035,.45*amp):
            out=harmonic_adjust(t,out,period)
            continue
        offsets=[(x+z)/2 for x,z in zip(a,b)]; center=med(offsets)
        out=[v-offsets[min(7,int((x%period)*8/period))]+center for x,v in zip(t,out)]
    return out

def rule_c(t,y):
    n=len(y)
    if n<15:
        return False
    hist=y[:-5]
    base=med(hist)
    tol=max(.045,3.0*mad(hist,base))
    j=n
    while j>0 and y[j-1]>base+tol:
        j-=1
    count=n-j
    if not 2<=count<=5:
        return False

    if any(b and e-i>=3 for i,e,b in runs([v>base+tol for v in y[:j]])):
        return False

    level=med(y[j:])
    for i in range(max(0,j-4)):
        if abs(med(y[i:i+5])-level)<=tol*.65:
            return False
    return True

def time_bins(t,y,limit=MAX_BINS):
    n=len(t)
    if n<=limit:

        delta=[b-a for a,b in zip(t,t[1:]) if b>a]
        if delta and max(delta)<=4*med(delta) and len(delta)==n-1:
            return t[:],y[:],[1.0]*n
    width=max((t[-1]-t[0])/limit,1e-12)
    groups=[]; i=0
    while i<n:
        key=int((t[i]-t[0])/width); j=i+1
        while j<n and int((t[j]-t[0])/width)==key:
            j+=1
        groups.append((i,j)); i=j
    ts=[]; ys=[]; ws=[]

    extra=max(1,limit//max(1,len(groups)))
    for i,j in groups:
        chunks=min(extra,max(1,(j-i)//5))
        for c in range(chunks):
            a=i+(j-i)*c//chunks; b=i+(j-i)*(c+1)//chunks
            ts.append(med(t[a:b])); ys.append(med(y[a:b])); ws.append(1/chunks)
    return ts,ys,ws

def noise_scale(y):
    d=[b-a for a,b in zip(y,y[1:])]
    return max(.006,mad(d)/math.sqrt(2)) if d else .006

def fit_basis(y,w,z,noise):
    sw=sum(w); sx=sy=sxx=sxy=0.0
    for v,q,x in zip(y,w,z):
        qx=q*x; sx+=qx; sy+=q*v; sxx+=qx*x; sxy+=qx*v
    den=sxx-sx*sx/sw
    if den<=1e-12:
        return None
    a=(sxy-sx*sy/sw)/den
    if a<=0:
        return None
    b=(sy-a*sx)/sw

    delta=max(.035,2.5*noise)
    sw=sx=sy=sxx=sxy=0.0
    for v,q,x in zip(y,w,z):
        r=abs(v-b-a*x)
        if r>delta:q*=delta/r
        sw+=q; qx=q*x; sx+=qx; sy+=q*v; sxx+=qx*x; sxy+=qx*v
    den=sxx-sx*sx/sw
    if den>1e-12:
        aa=(sxy-sx*sy/sw)/den
        if aa>0:
            a=aa; b=(sy-a*sx)/sw
    loss=0.0
    for v,q,x in zip(y,w,z):
        r=abs(v-b-a*x)
        loss+=q*(r*r if r<=delta else delta*(2*r-delta))
    return loss,b,a

def basis(t,kind,on,end=None,shape=1.0):
    if kind=='step':
        return [float(x>=on) for x in t]
    if kind=='rise':
        span=max(t[-1]-on,1e-12)
        return [((x-on)/span)**shape if x>on else 0.0 for x in t]
    if kind=='two':
        span=max(t[-1]-on,1e-12); knee=shape[0]; ratio=shape[1]
        norm=knee+ratio*(1-knee)
        return [(u if u<=knee else knee+ratio*(u-knee))/norm if u>0 else 0.0
                for u in ((x-on)/span for x in t)]
    if kind=='box':
        return [float(on<=x<=end) for x in t]
    if kind=='pulse':
        up,down=shape; span=max(end-on,1e-12)
        return [max(0.0,min(1.0,u/up,(1-u)/down))
                for u in ((x-on)/span for x in t)]
    raise ValueError(kind)

def linear_seeds(t,y,w):
    n=len(t); W=sum(w); mean=sum(q*v for q,v in zip(w,y))/W
    span=max(t[-1]-t[0],1e-12); x=[(v-t[0])/span for v in t]
    cy=[v-mean for v in y]
    pre_w=pre_y=0.; steps=[]; hinges=[]
    for i in range(1,n):
        pre_w+=w[i-1]; pre_y+=w[i-1]*cy[i-1]
        if 2<=i<=n-3 and pre_y<0 and 0<pre_w<W:
            steps.append((pre_y*pre_y*W/(pre_w*(W-pre_w)),i))
    sw=sx=sxx=sy=sxy=0.
    for i in range(n-1,-1,-1):
        a=x[i]; v=cy[i]; q=w[i]
        if 1<=i<=n-3:
            z=sx-a*sw; zz=sxx-2*a*sx+a*a*sw; zy=sxy-a*sy
            den=zz-z*z/W
            if den>1e-12 and zy>0: hinges.append((zy*zy/den,i))
        sw+=q; sx+=q*a; sxx+=q*a*a; sy+=q*v; sxy+=q*a*v
    return heapq.nlargest(8,steps),heapq.nlargest(8,hinges)

def quick_gain(y,w,z,mean,W):
    a=b=c=0.
    for v,q,x in zip(y,w,z):
        if x:
            qx=q*x; a+=qx; b+=qx*x; c+=qx*(v-mean)
    den=b-a*a/W
    return c*c/den if den>1e-12 and c>0 else -1.

def search_models(t,y,w,noise):
    n=len(t); total=sum(w); delta=max(.035,2.5*noise)
    mean=sum(v*q for v,q in zip(y,w))/total
    b=med(y)
    null=sum(q*(r*r if r<=delta else delta*(2*r-delta)) for q,r in zip(w,[abs(v-b) for v in y]))
    penalty=max(noise,.009)**2*math.log(max(8,total)); min_amp=max(.035,1.8*noise)
    best={}; pool={}
    def offer(kind,on,end=None,shape=1.):
        if on<t[0] or on>=t[-1] or (end is not None and end<=on): return
        z=basis(t,kind,on,end,shape)
        positive=sum(1 for v in z if v>0)
        if positive<3 or n-positive<2:return
        gain=quick_gain(y,w,z,mean,total)
        if gain<0:return

        key=(kind,shape) if kind=='rise' else (kind,)
        row=(gain,on,end,shape)
        a=pool.setdefault(key,[]); a.append(row); a.sort(key=lambda r:r[0],reverse=True)
        del a[4:]
    def robust(kind,on,end,shape):
        result=fit_basis(y,w,basis(t,kind,on,end,shape),noise)
        if result is None:return
        loss,base,amp=result
        if amp<min_amp:return
        score=loss+{'step':3,'rise':4,'two':5,'box':5,'pulse':6}[kind]*penalty
        if kind not in best or score<best[kind][0]:best[kind]=(score,kind,on,end,shape,base,amp)
    def flush():
        for key,rows in pool.items():
            for _,on,end,shape in rows:robust(key[0],on,end,shape)
        pool.clear()
    def midpoint(i):return (t[i-1]+t[i])/2
    steps,hinges=linear_seeds(t,y,w)
    for _,i in steps: offer('step',midpoint(i))
    flush()
    if 'step' in best:
        step=best['step'];i=bisect.bisect_left(t,step[2]);a=y[:i];b1=y[i:];d=step[6]
        if len(a)>=3 and len(b1)>=3 and d>=max(.07,5*noise) and max(mad(a),mad(b1))<=d*.12:
            if max(abs(med(a[:len(a)//2])-med(a[len(a)//2:])),abs(med(b1[:len(b1)//2])-med(b1[len(b1)//2:])))<=d*.12:
                if sum(abs(v-step[5])>d*.25 for v in a)<=len(a)*.04 and sum(abs(v-step[5]-d)>d*.25 for v in b1)<=len(b1)*.04:
                    if null-step[0]>max(3*penalty,.035*null):return step

    stride=max(1,n//48)
    indices=sorted(set(range(2,n-2,stride))|{n-3}|{max(2,i) for _,i in hinges})
    for i in indices:
        for p in (.4,.7,1.,1.5,2.,3.):offer('rise',midpoint(i),shape=p)
    flush()
    if 'rise' in best:
        i=bisect.bisect_left(t,best['rise'][2])
        for j in range(max(2,i-stride-1),min(n-2,i+stride+2)):
            for p in (.4,.7,1.,1.5,2.,3.):offer('rise',midpoint(j),shape=p)
        flush()
        i=bisect.bisect_left(t,best['rise'][2])
        for j in sorted(set(max(2,min(n-3,i+d)) for d in (-2*stride,-stride,0,stride)) | {max(2,min(n-3,k)) for _,k in hinges[:4]}):
            for knee in (.25,.5,.75):
                for ratio in (.12,.35,3.,8.):offer('two',midpoint(j),shape=(knee,ratio))
        flush()
    sw=[0.]; sy=[0.]
    for v,q in zip(y,w):sw.append(sw[-1]+q);sy.append(sy[-1]+q*v)
    def rect_gain(i,j):
        a=sw[j]-sw[i];c=total-a
        if a<=0 or c<=0:return -1.
        x=(sy[j]-sy[i])/a; z=(sy[-1]-sy[j]+sy[i])/c
        return a*c/total*(x-z)**2 if x>z else -1.
    grid=sorted(set(range(2,n-2,max(1,n//48)))|{n-3})
    intervals=sorted(((rect_gain(i,j),i,j) for i in grid for j in grid if j-i>=3),reverse=True)[:8]
    spk_th=med(y)+max(.055,2.4*noise)
    extra=[(rect_gain(i,j),i,j) for i,j,flag in runs([v>spk_th for v in y]) if flag and j-i>=3 and i>=2 and j<=n-2]
    intervals+=heapq.nlargest(8,extra)
    for _,i,j in intervals:
        for a in range(max(2,i-stride),min(n-4,i+stride)+1):
            for e in (max(a+3,j-stride),j,min(n-2,j+stride)):
                if a+3<=e<=n-2:

                    on, end = midpoint(a), midpoint(e)
                    aa, ee = bisect.bisect_left(t,on), bisect.bisect_right(t,end)
                    if ee-aa<3 or n-ee+aa<2:continue
                    gain=rect_gain(aa,ee)
                    if gain<0:continue
                    arr=pool.setdefault(('box',),[])
                    arr.append((gain,on,end,1.));arr.sort(key=lambda r:r[0],reverse=True)
                    del arr[4:]
    flush()
    if 'box' in best:
        a=bisect.bisect_left(t,best['box'][2]);e=bisect.bisect_left(t,best['box'][3]);d=max(stride,(e-a)//3,1)
        starts=sorted(set(max(2,min(n-4,a+x)) for x in (-2*d,-d,0,d)))
        ends=sorted(set(max(4,min(n-2,e+x)) for x in (-d,0,d,2*d)))
        for i in starts:
            for j in ends:
                if j-i>=3:
                    for sh in ((.5,.5),(.25,.75),(.75,.25),(.2,.2),(.1,.5),(.5,.1)):
                        offer('pulse',midpoint(i),midpoint(j),sh)
        flush()
    if not best:return None
    winner=min(best.values(),key=lambda r:r[0])
    if null-winner[0]<max(3*penalty,.035*null):return None
    return winner

def simplex_minimize(evaluate,seed,steps,iterations=60):
    n=len(seed)
    vertices=[tuple(seed)]+[tuple(v+(steps[i] if i==j else 0) for i,v in enumerate(seed)) for j in range(n)]
    for _ in range(iterations):
        vertices.sort(key=evaluate); a=vertices[0]; c=vertices[-1]
        if max(abs(x-y) for v in vertices[1:] for x,y in zip(a,v))<.00005: break
        m=tuple(sum(v[i] for v in vertices[:-1])/n for i in range(n))
        r=tuple(2*x-y for x,y in zip(m,c)); fr=evaluate(r)
        if fr<evaluate(a):
            e=tuple(3*x-2*y for x,y in zip(m,c)); vertices[-1]=e if evaluate(e)<fr else r
        elif fr<evaluate(vertices[-2]): vertices[-1]=r
        else:
            q=tuple((x+y)/2 for x,y in zip(m,r if fr<evaluate(c) else c))
            if evaluate(q)<min(fr,evaluate(c)): vertices[-1]=q
            else: vertices=[a]+[tuple((x+y)/2 for x,y in zip(a,v)) for v in vertices[1:]]
    return min(vertices,key=evaluate)

def refine_pulse(t,y,model,noise):
    _,kind,on,end,sh,base,amp=model
    origin=t[0];span=t[-1]-origin
    if len(t)<=1600:bt=t;by=y;w=[1.]*len(t)
    else:bt,by,w=time_bins(t,y,1024)
    bt=[(x-origin)/span for x in bt];sigma=noise_scale(by)
    a=(on-origin)/span;b=(end-origin)/span;width=b-a
    best=(float('inf'),on);cache={}
    for tri in (True,False):
        def loss(v):
            if tri:l,p,h=v;q=p
            else:l,p,q,h=v
            if not 0<=l<p<=q<h<=1 or p-l<.001 or h-q<.001:return float('inf')
            key=(tri,tuple(round(x,9) for x in v))
            if key not in cache:
                z=[max(0,min(1,(x-l)/(p-l),(h-x)/(h-q))) for x in bt]
                f=fit_basis(by,w,z,sigma)
                cache[key]=f[0]+(0 if tri else sigma*sigma*math.log(max(8,sum(w)))) if f else float('inf')
            return cache[key]
        initial=[]
        p=a+width*sh[0];q=b-width*sh[1]
        initial.append((a,(p+q)/2,b) if tri else (a,p,q,b))
        for l in (max(0,a-width*.12),a,min(b-.005,a+width*.08)):
            for f in (.25,.5,.75):
                initial.append((l,l+(b-l)*f,b) if tri else (l,l+(b-l)*f*.75,l+(b-l)*(.25+f*.75),b))
        initial.sort(key=loss)
        v=simplex_minimize(loss,initial[0],[max(.003,width*.07)]*len(initial[0]),65)
        sc=loss(v)
        if sc<best[0]:best=(sc,origin+v[0]*span)
    return best[1]

def original_fit(y,w,z,noise,raw,initial_weights=None):
    weights=initial_weights if initial_weights is not None else [q/max(v*v,1e-24) for q,v in zip(w,raw)]
    for iteration in range(2):
        sw=sx=sy=sxx=sxy=0.
        for q,v,x in zip(weights,raw,z):
            qx=q*x;sw+=q;sx+=qx;sy+=q*v;sxx+=qx*x;sxy+=qx*v
        den=sxx-sx*sx/sw
        if den<=1e-15:return None
        a=(sxy-sx*sy/sw)/den;b=(sy-a*sx)/sw
        if a<=0 or b<=0:return None
        pred=[b+a*x for x in z]
        delta=max(.035,2.5*noise)
        residual=[abs(math.log10(v/u)) for v,u in zip(raw,pred)]
        if iteration==0:
            weights=[q/max(u*u,1e-24)*(delta/r if r>delta else 1.) for q,u,r in zip(w,pred,residual)]
    return sum(q*(r*r if r<=delta else delta*(2*r-delta)) for q,r in zip(w,residual))

def refine_ramp(t,y,model,noise):
    _,kind,on,end,shape,base,amp=model
    span=t[-1]-t[0];origin=t[0];n=len(t)
    if n<=1600:bt=[(x-origin)/span for x in t];by=y;bw=[1.]*n
    else:
        width=span/1024;groups=defaultdict(list)
        for x,v in zip(t,y):groups[min(1023,int((x-origin)/width))].append((x,v))
        bt=[];by=[];bw=[]
        typical=med([len(g) for g in groups.values()]);cap=max(2,typical*3)
        for g in groups.values():
            bt.append((sum(x for x,v in g)/len(g)-origin)/span)
            vals=[v for x,v in g];center=med(vals);tol=max(.025,4*mad(vals,center))
            by.append(sum(max(center-tol,min(center+tol,v)) for v in vals)/len(vals))
            bw.append(min(cap,len(g))/max(1,typical))
    sigma=noise_scale(by);penalty=max(sigma,.006)**2
    center=med(by);raw=[10**max(-12,min(12,v-center)) for v in by]
    initial_weights=[q/max(v*v,1e-24) for q,v in zip(bw,raw)]
    cache={}
    def score(v,domain):
        a,p=v
        if not 0<=a<.98 or not .22<=p<=4:return float('inf')
        key=(domain,round(a,10),round(p,8))
        if key not in cache:
            inv=1/(1-a)
            z=[((x-a)*inv)**p if x>a else 0.0 for x in bt]
            if domain:
                loss=original_fit(by,bw,z,sigma,raw,initial_weights)
            else:
                f=fit_basis(by,bw,z,sigma);loss=f[0] if f else None
            cache[key]=loss+.5*penalty*math.log(p)**2 if loss is not None else float('inf')
        return cache[key]
    a=(on-origin)/span; mid=a+(1-a)*.5**(1/shape)
    seeds=[(a,shape)]
    for p in (.4,.7,1.,1.5,2.,3.):
        q=.5**(1/p);v=(mid-q)/(1-q);seeds.append((min(.97,max(0,v)),p))
    best=(float('inf'),a)
    for domain in ((False,True) if amp>=.12 else (False,)):
        def evaluate(v):return score(v,domain)
        seed=min(seeds,key=evaluate)
        v=simplex_minimize(evaluate,seed,(.025,.18),36)
        complexity=penalty*math.log(max(8,sum(bw)))
        domain_cost=penalty*4 if domain else 0
        loss=evaluate(v)+complexity+domain_cost
        if loss<best[0]:best=(loss,v[0])

        for p in ((.5,1.,2.) if n>=1000 or (n<200 and span>=120) else ()):
            candidates=[(i/12,p) for i in range(12)]+[(seed[0],p),(v[0],p)]
            x=min(candidates,key=evaluate)[0]
            l=max(0.,x-.10);h=min(.979,x+.10)
            ratio=(math.sqrt(5)-1)/2
            u=h-ratio*(h-l);z=l+ratio*(h-l)
            fu,fz=evaluate((u,p)),evaluate((z,p))
            for _ in range(14):
                if fu<fz:
                    h,z,fz=z,u,fu
                    u=h-ratio*(h-l);fu=evaluate((u,p))
                else:
                    l,u,fu=u,z,fz
                    z=l+ratio*(h-l);fz=evaluate((z,p))
            x=(l+h)/2;loss=evaluate((x,p))+domain_cost
            if loss<best[0]:best=(loss,x)
    return origin+best[1]*span

def refine_two(t,y,model,noise,check=False):

    bt,by,w=time_bins(t,y,512)
    origin=bt[0];span=bt[-1]-origin
    if span<=0:return None if check else model[2]
    x=[(v-origin)/span for v in bt]
    W=sum(w);mean=sum(q*v for q,v in zip(w,by))/W
    cy=[v-mean for v in by];total=sum(q*v*v for q,v in zip(w,cy))
    moments=[(0.,0.,0.,0.,0.)]
    for z,v,q in reversed(list(zip(x,cy,w))):
        sw,sx,sxx,sy,sxy=moments[-1]
        moments.append((sw+q,sx+q*z,sxx+q*z*z,sy+q*v,sxy+q*z*v))
    moments.reverse()
    def stats(a):
        sw,sx,sxx,sy,sxy=moments[bisect.bisect_right(x,a)]
        return sx-a*sw,sxx-2*a*sx+a*a*sw,sxy-a*sy,sw,sx,sxx
    def score(a,b):
        if not 0<=a<b<.98 or b-a<.015:return float('inf')
        A,aa,ay,_,_,_=stats(a);B,bb,byy,sw,sx,sxx=stats(b)
        ab=sxx-(a+b)*sx+a*b*sw-A*B/W
        aa-=A*A/W;bb-=B*B/W;den=aa*bb-ab*ab
        if den<=1e-12:return float('inf')
        m=(ay*bb-byy*ab)/den;k=(byy*aa-ay*ab)/den
        if m<=0 or m+k<=0:return float('inf')
        if check and abs(k)<.35*max(m,m+k):return float('inf')
        return max(0.,total-m*ay-k*byy)
    seed=max(0.,(model[2]-origin)/span)
    knee=seed+(1-seed)*(model[4][0] if model[1]=='two' else .5)
    grid=sorted(set([i/32 for i in range(32)]+[seed,knee]))
    best=min(((score(a,b),a,b) for a in grid for b in grid if b>a),default=(float('inf'),seed,knee))
    if not math.isfinite(best[0]):return None if check else model[2]
    v=simplex_minimize(lambda v:score(*v),best[1:],(.02,.02),45)
    if check:

        z=basis(bt,'rise',model[2],shape=model[4]);f=fit_basis(by,w,z,noise)
        loss=score(*v)
        if not f or loss>.18*f[0] or f[0]-loss<8*noise*noise*math.log(max(8,W)):
            return None
    return origin+v[0]*span

def refine_initial(t,y,model,noise,off_brackets=()):
    _,kind,on,end,sh,base,amp=model
    if kind=='two':return refine_two(t,y,model,noise)
    if kind=='rise' and noise<=.009 and model[4]>=1.5:
        tau=refine_two(t,y,model,noise,True)
        if tau is not None:return tau
    if kind=='rise' and (len(t)>=200 or noise<.012 or t[-1]-t[0]>=120):
        return refine_ramp(t,y,model,noise)
    if kind in ('step','box'):

        cut=base+amp/2
        i=bisect.bisect_left(t,on)
        radius=max(4,min(256,len(t)//20))
        candidates=[]
        for j in range(max(1,i-radius),min(len(t)-2,i+radius)+1):
            left=y[max(0,j-3):j]; right=y[j:j+3]
            if med(left)<cut<=med(right) and y[j]>=cut:
                candidates.append(j)
        if candidates:
            j=min(candidates,key=lambda k:abs((t[k-1]+t[k])/2-on))
            if any(t[j-1]<=a and b<=t[j] for a,b in off_brackets):

                return t[j]
            return (t[j-1]+t[j])/2
        return on
    if kind=='pulse':return refine_pulse(t,y,model,noise)

    bt,by,bw=time_bins(t,y,1536 if kind in ('rise','two') and len(t)>=10000 else 768)
    span=t[-1]-t[0]
    radius=max(2.0,span/45)
    lo=max(t[0],on-radius);hi=min(t[-1],on+radius)
    grid=[lo+(hi-lo)*i/32 for i in range(33)]+[on]
    best=(float('inf'),on)
    shapes=[sh]
    if kind=='rise':
        shapes=sorted(set([sh,max(.25,sh-.2),sh+.2]))
    best_shape=sh
    shape_penalty=max(noise,.006)**2*math.log(max(8,sum(bw)))
    for tau in grid:
        if tau>=t[-1] or (end is not None and tau>=end):
            continue
        for p in shapes:
            fit=fit_basis(by,bw,basis(bt,kind,tau,end,p),noise)
            score=fit[0]+(shape_penalty if p!=sh else 0.0) if fit else float('inf')
            if fit and fit[2]>=max(.025,noise) and score<best[0]:
                best=(score,tau); best_shape=p
    scale=(hi-lo)/32
    for _ in range(2):
        center=best[1]
        for tau in (center+scale*j/4 for j in range(-4,5)):
            if t[0]<=tau<t[-1]:
                fit=fit_basis(by,bw,basis(bt,kind,tau,end,best_shape),noise)
                score=fit[0]+(shape_penalty if best_shape!=sh else 0.0) if fit else float('inf')
                if fit and score<best[0]: best=(score,tau)
        scale*=.25
    return best[1]

def extrapolate(t,y,model,noise,old):

    n=len(t); span=t[-1]-t[0]; origin=t[0]
    if n<35 or span>730 or n>1600 or noise<.012: return old
    if model[1]!='rise': return old
    x=[(v-origin)/span for v in t]; w=[1.]*n
    amp=model[6]; sig=noise_scale(y); penalty=max(sig,.006)**2*math.log(n)
    center=med(y); raw=[10**max(-12,min(12,v-center)) for v in y]; iw=[1/max(v*v,1e-24) for v in raw]
    def score(a,p,domain):
        if not .035<=a<=.88:return float('inf')
        z=[((v-a)/(1-a))**p if v>a else 0. for v in x]
        if domain: f=original_fit(y,w,z,sig,raw,iw);return f if f is not None else float('inf')
        f=fit_basis(y,w,z,sig);return f[0] if f else float('inf')
    def minimize(p,domain):
        grid=[i/32 for i in range(2,29)]+[(old-origin)/span]
        a=min(grid,key=lambda a:score(a,p,domain));l=max(.035,a-.05);h=min(.88,a+.05)
        if l>=h:return float('inf'),a
        g=.6180339887498949;u=h-g*(h-l);v=l+g*(h-l);fu=score(u,p,domain);fv=score(v,p,domain)
        for _ in range(15):
            if fu<fv:h,v,fv=v,u,fu;u=h-g*(h-l);fu=score(u,p,domain)
            else:l,u,fu=u,v,fv;v=l+g*(h-l);fv=score(v,p,domain)
        a=(l+h)/2;return score(a,p,domain),a
    canonical=[]
    for d in (False,True):
        for p in (.5,1.,2.):
            loss,a=minimize(p,d);canonical.append((loss+(2*sig*sig if d else 0),a,p,d))
    best=min(canonical)

    a0=(old-origin)/span
    flex=min(score(a0,p,d)+(2*sig*sig if d else 0) for p in (.4,.5,.7,1.,1.3,1.5,2.,2.5,3.,model[4]) for d in (False,True))
    if abs(math.log(best[2])) > abs(math.log(model[4])) + .05 and best[2]!=1. and best[0]>flex-penalty: return old
    if best[0] <= flex+penalty*.5 and (abs(math.log(best[2]/model[4])) <= .42 or best[0] < flex-penalty):
        refined = origin + best[1] * span
        return old if old - refined > 4.0 else refined
    return old

def fast_original_fit(w, z, noise, raw, w_init):
    dl = max(0.035, 2.5 * noise)
    log10 = math.log10
    sw = sx = sy = sxx = sxy = 0.0
    for q, v, x in zip(w_init, raw, z):
        qx = q * x
        sw += q
        sx += qx
        sy += q * v
        sxx += qx * x
        sxy += qx * v
    den = sxx - sx * sx / sw
    if den <= 1e-15:
        return None
    a = (sxy - sx * sy / sw) / den
    b = (sy - a * sx) / sw
    if a <= 0.0 or b <= 0.0:
        return None
    sw = sx = sy = sxx = sxy = 0.0
    for q0, v, x in zip(w, raw, z):
        u = b + a * x
        r = abs(log10(v / u))
        q = q0 / max(u * u, 1e-24) * (dl / r if r > dl else 1.0)
        qx = q * x
        sw += q
        sx += qx
        sy += q * v
        sxx += qx * x
        sxy += qx * v
    den = sxx - sx * sx / sw
    if den > 1e-15:
        aa = (sxy - sx * sy / sw) / den
        bb = (sy - aa * sx) / sw
        if aa > 0.0 and bb > 0.0:
            a, b = aa, bb
    loss = 0.0
    for q0, v, x in zip(w, raw, z):
        r = abs(log10(v / (b + a * x)))
        loss += q0 * (r * r if r <= dl else dl * (2.0 * r - dl))
    return loss

def fast_ramp(t, y, model):
    _, _, on, _, sh, _, amp = model
    t0, sp, n = t[0], t[-1] - t[0], len(t)
    lim = 320 if n > 10000 else 384
    if n <= lim:
        bt, by, bw = [(x - t0) / sp for x in t], y, [1.0] * n
    else:
        btr, by, bw = time_bins(t, y, lim)
        bt = [(x - t0) / sp for x in btr]
    sig = noise_scale(by)
    pen = max(sig, 0.006) ** 2
    c = med(by)
    raw = [10.0 ** max(-12.0, min(12.0, v - c)) for v in by]
    w_init = [q / max(v * v, 1e-24) for q, v in zip(bw, raw)]
    cache = {}

    def score(v, dom):
        a, p = v
        if not (0.0 <= a < 0.98 and 0.22 <= p <= 4.0):
            return float('inf')
        key = (dom, round(a, 7), round(p, 5))
        if key not in cache:
            inv = 1.0 / (1.0 - a)
            z = [((x - a) * inv) ** p if x > a else 0.0 for x in bt]
            ls = fast_original_fit(bw, z, sig, raw, w_init) if dom else (lambda f: f[0] if f else None)(fit_basis(by, bw, z, sig))
            cache[key] = ls + 0.5 * pen * math.log(p) ** 2 if ls is not None else float('inf')
        return cache[key]

    a0 = (on - t0) / sp
    mid = a0 + (1.0 - a0) * (0.5 ** (1.0 / sh))
    seeds = [(a0, sh)] + [(min(0.97, max(0.0, (mid - 0.5 ** (1.0 / p)) / (1.0 - 0.5 ** (1.0 / p)))), p) for p in (0.4, 0.7, 1.0, 1.5, 2.0, 3.0)]
    best = (float('inf'), a0)
    comp = pen * math.log(max(8.0, sum(bw)))
    gr = 0.6180339887498949
    for dom in ((False, True) if amp >= 0.08 else (False,)):
        ev = lambda v, d=dom: score(v, d)
        sd = min(seeds, key=ev)
        v = simplex_minimize(ev, sd, (0.025, 0.18), 28)
        dc = 1.0 * pen if dom else 0.0
        ls = ev(v) + comp + dc
        if ls < best[0]:
            best = (ls, v[0])
        for p in ((1.0,) if dom else (0.5, 1.0, 2.0)):
            x0 = min([(i / 12.0, p) for i in range(12)] + [(sd[0], p), (v[0], p)], key=ev)[0]
            l, h = max(0.0, x0 - 0.10), min(0.979, x0 + 0.10)
            u, z = h - gr * (h - l), l + gr * (h - l)
            fu, fz = ev((u, p)), ev((z, p))
            for _ in range(11):
                if fu < fz:
                    h, z, fz = z, u, fu
                    u = h - gr * (h - l)
                    fu = ev((u, p))
                else:
                    l, u, fu = u, z, fz
                    z = l + gr * (h - l)
                    fz = ev((z, p))
            xm = 0.5 * (l + h)
            ls = ev((xm, p)) + dc
            if ls < best[0]:
                best = (ls, xm)
    return t0 + best[1] * sp

def refine(t,y,model,noise,off_brackets=()):
    if model[1]=='rise' and 35<=len(t)<=1600 and t[-1]-t[0]<=730:
        shape,amp=model[4],model[6]
        if .7<=shape<=1.0:
            refined = fast_ramp(t,y,model)
            original = refine_initial(t,y,model,noise,off_brackets)
            return original if original - refined > 4.0 else refined
        if amp>=.6:
            return refine_initial(t,y,model,noise,off_brackets)
    onset=refine_initial(t,y,model,noise,off_brackets)
    return extrapolate(t,y,model,noise,onset)

def edge_step(t,y):
    n=len(t)
    if n<15: return None

    for k in list(range(3,min(12,n-6)))+list(range(max(3,n-12),n-5)):
        if med(y[k:k+4])-med(y[max(0,k-3):k])<.055: continue
        a,b=med(y[:k]),med(y[k:]); d=b-a
        if d<max(.055,5*mad(y[:k],a),5*mad(y[k:],b)): continue
        cut=(a+b)/2
        if sum(v>=cut for v in y[:k])>max(0,k//20): continue
        if sum(v<cut for v in y[k:])>max(0,(n-k)//20): continue
        if not all(v<cut for v in y[max(0,k-3):k]) or not all(v>=cut for v in y[k:k+min(4,n-k)]): continue
        if abs(med(y[:max(1,k//2)])-med(y[k//2:k]))>d*.2: continue
        m=k+(n-k)//2
        if abs(med(y[k:m])-med(y[m:]))>d*.2: continue
        return (t[k-1]+t[k])/2
    return None

def abrupt_step(t,y,w,noise,late_model=None):
    n=len(y)
    if n<9:return None
    steps,_=linear_seeds(t,y,w)
    for _,k in steps:
        if k<4 or n-k<4:continue
        pre,post=y[:k],y[k:]
        a,b=med(pre),med(post); d=b-a
        if late_model is not None:

            if t[k]<t[0]+.75*(t[-1]-t[0]) or not .06<=d<=.18 or d<2*noise or n-k<5:continue
        elif d<max(.045,2.5*noise):continue

        h=min(6,max(3,min(k,n-k)//3))
        local=med(post[:h])-med(pre[-h:])
        local2=med(post[:2])-med(pre[-2:])
        if late_model is None:
            if local<.60*d or local2<.65*d:continue
        elif max(local,local2)<.65*d or min(local,local2)<.35*d:continue
        if max(abs(med(pre[:k//2])-med(pre[k//2:])),
               abs(med(post[:len(post)//2])-med(post[len(post)//2:])))>max(.016,(.35 if late_model is not None else .24)*d,noise):continue
        if max(mad(pre,a),mad(post,b))>max(.022,(.48 if late_model is not None else .30)*d):continue
        cut=(a+b)/2
        fraction=.20 if late_model is not None else .10
        if sum(v>=cut for v in pre)>max(1,fraction*k) or sum(v<cut for v in post)>max(1,fraction*(n-k)):continue
        if late_model is not None:
            f=fit_basis(y,w,[float(i>=k) for i in range(n)],noise)
            if f is None or f[0]+3*max(noise,.009)**2*math.log(max(8,sum(w)))>1.06*late_model[0]:continue
        return (0.,'step',(t[k-1]+t[k])/2,None,1.,a,d)
    return None

def _refine_step_raw(t, y, approx_t, c1, c2, off_brackets=()):
    n = len(t)
    span = max(t[-1] - t[0], 1.0)
    rad = max(5.0, min(20.0, 0.12 * span))
    lo = bisect.bisect_left(t, approx_t - rad)
    hi = bisect.bisect_right(t, approx_t + rad)
    if hi - lo < 4:
        lo = max(0, bisect.bisect_left(t, approx_t) - 6)
        hi = min(n, lo + 12)
    st = t[lo:hi]
    sy = y[lo:hi]
    m = len(st)
    if m < 4:
        return approx_t, c1, c2
    pad = max(0.15, 0.8 * abs(c2 - c1))
    lo_c, hi_c = min(c1, c2) - pad, max(c1, c2) + pad
    wy = [min(max(v, lo_c), hi_c) for v in sy]
    ym = sum(wy) / m
    yc = [v - ym for v in wy]
    pre = 0.0
    best_red = -1.0
    best_k = -1
    best_pre = 0.0
    for k in range(1, m):
        pre += yc[k - 1]
        if st[k] <= st[k - 1]:
            continue
        post = -pre
        if post <= 0.0:
            continue
        red = (post * post) * m / (k * (m - k))
        if red > best_red:
            best_red = red
            best_k = k
            best_pre = pre
    if best_k <= 0:
        return approx_t, c1, c2
    rc1 = ym + best_pre / best_k
    rc2 = ym - best_pre / (m - best_k)
    t_left, t_right = st[best_k - 1], st[best_k]
    if any(t_left <= a and b <= t_right for a, b in off_brackets):
        return t_right, rc1, rc2
    return 0.5 * (t_left + t_right), rc1, rc2

def _ols_trend(ts, ys):
    n = len(ts)
    if n < 3 or ts[-1] <= ts[0]:
        return 0.0, 0.0, 0.0
    mt = sum(ts) / n
    my = sum(ys) / n
    stt = sty = 0.0
    for x, v in zip(ts, ys):
        dx = x - mt
        stt += dx * dx
        sty += dx * (v - my)
    if stt <= 1e-12:
        return 0.0, 0.0, 0.0
    slope = sty / stt
    inter = my - slope * mt
    res = [v - (inter + slope * x) for x, v in zip(ts, ys)]
    rss = sum(r * r for r in res)
    s2 = max(rss / max(1, n - 2), (mad(res) ** 2))
    se = math.sqrt(max(s2, 1e-12) / stt)
    return slope, slope * (ts[-1] - ts[0]), slope / se

def late_plateau(t,y,w,noise,at,clean,model,off_brackets):

    span=t[-1]-t[0]
    steps,_=linear_seeds(t,y,w)
    if not steps:return None
    _,k=steps[0]
    if t[k]<t[0]+.65*span or len(t)-k<5:return None
    f=fit_basis(y,w,[float(i>=k) for i in range(len(t))],noise)
    if not f:return None
    loss,b,d=f
    if not .065<=d<=.20 or d<2.5*noise:return None
    if loss>1.12*model[0]:return None
    tau,c1,c2=_refine_step_raw(at,clean,(t[k-1]+t[k])/2,b,b+d,off_brackets)
    width=min(max(7.,.15*span),.5*(tau-at[0]),.5*(at[-1]-tau))
    pre=[v for x,v in zip(at,clean) if tau-width<=x<tau]
    post=[v for x,v in zip(at,clean) if tau<=x<=tau+width]
    if len(pre)<3 or len(post)<3 or med(post)-med(pre)<.58*d:return None
    pb=[(x,v) for x,v in zip(t,y) if x>=tau]
    if len(pb)<6:return None
    pt,py=zip(*pb[max(1,len(pb)//10):])
    _,gain,stat=_ols_trend(pt,py)
    if gain>max(.035,.28*d) and stat>2.2:return None
    if mad(py)>max(.022,.40*d) or abs(med(py[:len(py)//2])-med(py[len(py)//2:]))>max(.035,.24*d,1.5*noise):return None
    return tau

def mild_drift(y,model):

    if model[1] not in ('step','rise','two'):return False
    s=sorted(y);n=len(s);h=max(2,n//10)
    contrast=s[n-1-h]-s[h]
    edge=med(y[-h:])-med(y[:h])
    return max(contrast,edge,model[6])<=.065

def classify(ts,vs):
    if len(ts)!=len(vs):
        raise ValueError('timestamps and values must have equal length')
    pairs=sorted((float(t),math.log10(max(float(v),1e-12))) for t,v in zip(ts,vs))
    if len(pairs)<15:
        return SHORT
    t=[p[0] for p in pairs]; y=[p[1] for p in pairs]
    if t[-1]-t[0]<14:
        return SHORT
    if max(y)==min(y):
        return NO
    off=prefix_floor(t,y,floor_mask(y))
    act=[i for i,b in enumerate(off) if not b]
    if len(act)<15 or (any(off) and t[act[-1]]-t[act[0]]<14):
        return SHORT
    restart=restart_recovery(t,y,off,restart_mask(t,y,off))
    active=[i for i in range(len(t)) if not off[i] and not restart[i]]
    if len(active)<5:
        return NO
    at=[t[i] for i in active]; raw=[y[i] for i in active]

    if rule_c(at,raw):
        return SHORT
    clean=suppress_glitches(raw)
    cycle=sparse_cycle(at,raw)
    if cycle is not raw:
        clean=suppress_glitches(cycle)
    else:
        clean,_=recurring_levels(at,clean)
        clean=seasonal_adjust(at,clean)
    off_brackets=[(t[i],t[j-1]) for i,j,b in runs(off) if b]
    edge=edge_step(at,clean)
    if edge is not None:
        return "step_stable",gap_onset(at,edge,off_brackets)
    bt,by,bw=time_bins(at,clean)
    if len(bt)<6:
        return NO
    noise=noise_scale(by)
    sharp=abrupt_step(bt,by,bw,noise)

    model=sharp if sharp is not None else search_models(bt,by,bw,noise)
    late_override=False
    if sharp is None and model is not None and model[1] in ('rise','two'):
        sharp=abrupt_step(bt,by,bw,noise,model)
        if sharp is not None:
            model=sharp
            late_override=True
    if sharp is None and model is not None and model[1] in ('rise','two'):
        brackets=[(t[i],t[j-1]) for i,j,b in runs(off) if b]
        tau=late_plateau(bt,by,bw,noise,at,clean,model,brackets)
        if tau is not None:return 'step_stable',gap_onset(at,tau,off_brackets)
    if model is not None and sharp is None and mild_drift(by,model):
        return NO
    if model is None:
        return NO
    _,kind,on,end,shape,base,amp=model
    if kind in ('box','pulse'):

        k=bisect.bisect_left(at,on)
        if k>=2 and med(clean[:k])>base+.60*amp:
            return NO
    label={'step':'step_stable','rise':'sustained_rise','two':'sustained_rise',
           'box':'spike_recovery','pulse':'spike_recovery'}[kind]
    off_brackets=[(t[i],t[j-1]) for i,j,b in runs(off) if b]

    if late_override and len(at)<=MAX_BINS and at[-1]-at[0]<=MAX_BINS and not off_brackets:
        onset=on
    else:
        onset=refine(at,clean,model,noise,off_brackets)
    if kind in ('step','box'):
        onset=gap_onset(at,onset,off_brackets)
    return label,float(min(t[-1],max(t[0],onset)))

def main():
    in_dir=os.environ.get('MAKEFUN_INPUT_DIR','/input')
    out_dir=os.environ.get('MAKEFUN_OUTPUT_DIR','/output')
    os.makedirs(out_dir,exist_ok=True)
    for fname in sorted(os.listdir(in_dir)):
        if not fname.endswith('.in'):
            continue
        with open(os.path.join(in_dir,fname),encoding='utf-8') as f:
            data=json.load(f)
        label,onset=classify(data['timestamps'],data['values'])
        with open(os.path.join(out_dir,fname[:-3]+'.out'),'w',encoding='utf-8') as f:
            json.dump({'label':label,'onset_time':onset},f,allow_nan=False)
            f.write('\n')

if __name__=='__main__':
    main()
