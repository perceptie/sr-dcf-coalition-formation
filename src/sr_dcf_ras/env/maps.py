"""Inflated 8-connected obstacle grid. Large maps use on-demand, disk-backed rows."""
import ctypes
import fcntl
import hashlib
import math
import os
import random
import subprocess
from functools import lru_cache
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
from .grid import GridWorld, LAYOUTS as ORIGINAL, GRID, INFLATION, RADIUS, SIZE

LAYOUTS = dict(ORIGINAL)
LAYOUTS['warehouse'] = [(x,y,.32,2.2) for x in (2.4,4.6,6.8,9.,11.2,13.4) for y in (4.4,11.6)]
# A 3-by-2 chamber grid; each internal partition has a single offset opening per segment.
LAYOUTS['multi_room'] = [(x,(a+b)/2,.20,(b-a)/2) for x,gaps in
                          [(5.2,[(0,2),(3.6,11),(12.6,16)]),(10.8,[(0,5),(6.6,13),(14.6,16)])]
                          for a,b in gaps] + [((a+b)/2,8,(b-a)/2,.20)
                          for a,b in ((0,1.2),(2.8,7.1),(8.9,13),(14.6,16))]
DIRECTIONS = [(1,0),(-1,0),(0,1),(0,-1),(1,1),(1,-1),(-1,1),(-1,-1)]
CACHE = Path(os.environ.get('SR_DCF_CACHE', ROOT/'cache'))
READ_ONLY_CACHE = os.environ.get('SR_DCF_READ_ONLY_CACHE') == '1'

@lru_cache(None)
def library():
    source = Path(__file__).with_name('tables.cpp')
    dest = CACHE / ('tables-'+hashlib.sha256(source.read_bytes()).hexdigest()[:12]+'.so')
    if not READ_ONLY_CACHE:
        CACHE.mkdir(exist_ok=True, parents=True)
        with (CACHE/'compile.lock').open('w') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not dest.exists():
                tmp = dest.with_suffix('.tmp')
                subprocess.run(['g++','-std=c++17','-O3','-shared','-fPIC',str(source),'-o',str(tmp)],check=True)
                tmp.replace(dest)
    fn = ctypes.CDLL(str(dest)).routes
    fn.argtypes = [ctypes.c_int,np.ctypeslib.ndpointer(np.int32,flags='C_CONTIGUOUS'),ctypes.c_int,
                   np.ctypeslib.ndpointer(np.float32,flags='C_CONTIGUOUS'),np.ctypeslib.ndpointer(np.int8,flags='C_CONTIGUOUS')]
    fn.restype = None
    return fn

class Map:
    def __init__(self, layout, size=16):
        if size not in (16,32,48,64):
            raise ValueError('size must be 16, 32, 48 or 64')
        self.layout, self.size = layout, size
        self.obstacles = [(x+i,y+j,hx,hy) for i in range(0,size,16) for j in range(0,size,16)
                          for x,y,hx,hy in LAYOUTS[layout]]
        cells = [(i,j) for i in range(1,round(size/GRID)) for j in range(1,round(size/GRID))
                 if self.clear((i*GRID,j*GRID))]
        self.xy = np.asarray(cells,dtype=float)*GRID
        self.ids = {c:n for n,c in enumerate(cells)}
        self.lookup = np.full((round(size/GRID)+1,)*2,-1,dtype=np.int32)
        for i,(x,y) in enumerate(cells):
            self.lookup[x,y] = i
        self.neighbors = np.full((len(cells),8),-1,np.int32)
        for n,(i,j) in enumerate(cells):
            for k,(a,b) in enumerate(DIRECTIONS):
                if a and b and ((i+a,j) not in self.ids or (i,j+b) not in self.ids):
                    continue
                self.neighbors[n,k] = self.ids.get((i+a,j+b),-1)
        tag = hashlib.sha256(self.neighbors.tobytes()+self.xy.tobytes()).hexdigest()[:16]
        self.directory = CACHE/f'{layout}-{size}-{tag}'
        self.fn = library()
        if READ_ONLY_CACHE:
            n = len(cells)
            self.dist = np.memmap(self.directory/'dist', dtype='f4', mode='r', shape=(n,n))
            self.first = np.memmap(self.directory/'first', dtype='i1', mode='r', shape=(n,n))
            self.ready = np.memmap(self.directory/'ready', dtype='u1', mode='r', shape=(n,))
            if not self.ready.all():
                raise ValueError(f'incomplete read-only cache: {self.directory}')
            return
        self.directory.mkdir(parents=True,exist_ok=True)
        with (self.directory/'init.lock').open('w') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            n = len(cells)
            for name,dtype,shape in [('dist','f4',(n,n)),('first','i1',(n,n)),('ready','u1',(n,))]:
                path = self.directory/name
                mode = 'r+' if path.exists() else 'w+'
                setattr(self,name,np.memmap(path,dtype=dtype,mode=mode,shape=shape))
        if size == 16:
            self.precompute()
    def clear(self,p):
        x,y=p
        return min(x,y,self.size-x,self.size-y)>INFLATION and not any(abs(x-cx)<=hx+INFLATION and
                        abs(y-cy)<=hy+INFLATION for cx,cy,hx,hy in self.obstacles)
    def ensure(self, sources):
        missing = np.asarray(sources).reshape(-1)
        missing = missing[~self.ready[missing].astype(bool)]
        if not len(missing):
            return
        with (self.directory/'rows.lock').open('w') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            unique=np.unique(missing)
            todo=unique[self.ready[unique]==0]
            for src in todo:
                self.fn(len(self.xy),self.neighbors,int(src),self.dist[src],self.first[src])
                self.ready[src]=1
    def precompute(self):
        self.ensure(np.arange(len(self.xy)))
    def cells(self,points):
        points=np.asarray(points)
        ij=np.clip(np.rint(points/GRID).astype(int),0,len(self.lookup)-1)
        ids=self.lookup[ij[...,0],ij[...,1]].copy().reshape(-1)
        for i in np.flatnonzero(ids<0):
            ids[i]=np.argmin(np.sum((self.xy-points.reshape(-1,2)[i])**2,axis=1))
        return ids.reshape(points.shape[:-1])
    def distances(self,starts,goals):
        a,b=self.cells(starts),self.cells(goals)
        self.ensure(a)
        ds=self.dist[a[:,None],b].astype(float)
        first=self.first[a[:,None],b]
        neighbor=self.neighbors[a[:,None],np.maximum(first,0)]
        ds+=np.linalg.norm(np.asarray(starts)[:,None]-self.xy[neighbor],axis=-1)-np.linalg.norm(self.xy[a,None]-self.xy[neighbor],axis=-1)
        ds+=np.linalg.norm(np.asarray(goals)-self.xy[b],axis=-1)
        return np.where(a[:,None]==b,np.linalg.norm(np.asarray(starts)[:,None]-goals,axis=-1),ds)
    def route(self,p,q):
        a,b=self.cells(np.asarray([p,q]))
        # Reverse distances let us walk without computing rows for intermediate nodes.
        self.ensure([b])
        forward=[]
        while a!=b:
            if self.ready[a]:
                k = self.first[a,b]
                if k < 0:
                    raise ValueError('disconnected map')
                a = self.neighbors[a,k]
                forward.append(tuple(self.xy[a]))
                continue
            # Descend the exact distance-to-go; preserve fixed neighbor order for ties.
            neighbors=self.neighbors[a]
            cost=self.dist[b,np.maximum(0,neighbors)]+np.asarray([GRID]*4+[GRID*math.sqrt(2)]*4)
            cost[neighbors<0]=np.inf
            a=neighbors[np.argmin(cost)]
            if not np.isfinite(np.min(cost)):
                raise ValueError('disconnected map')
            forward.append(tuple(self.xy[a]))
        return forward+[tuple(q)]
    def sample(self,seed,n,spacing=.9):
        order=list(range(len(self.xy)))
        random.Random(seed).shuffle(order)
        chosen=[]
        for i in order:
            point=tuple(self.xy[i])
            if all(math.dist(point,p)>=spacing for p in chosen):
                chosen.append(point)
                if len(chosen)==n:
                    return chosen
        raise ValueError('insufficient sites')

@lru_cache(None)
def get_map(layout,size=16):
    return Map(layout,size)

