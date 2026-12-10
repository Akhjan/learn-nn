import math, sys, os
S=1024; C=512; R=360
ANG=[-90+45*k for k in range(8)]
PAL={'bg0':'#171C27','bg1':'#0B0D12','mint':'#4FD1A5','amber':'#F5B04A','red':'#E11D48','rose':'#FB7185','strand':'#262C3C','track':'#2A3042'}
TINT={'bg0':'#000000','bg1':'#000000','mint':'#CFCFCF','amber':'#9A9A9A','red':'#FFFFFF','rose':'#FFFFFF','strand':'#333333','track':'#3A3A3A'}
def pt(r,a): a=math.radians(a); return (C+r*math.cos(a), C+r*math.sin(a))
def f(p): return f"{p[0]:.1f},{p[1]:.1f}"
def oct(r): return " ".join(f(pt(r,a)) for a in ANG+[ANG[0]])
def head(p,bg):
    s=[f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {S} {S}" width="{S}" height="{S}">',
       '<defs>',
       f'<radialGradient id="bg" cx="50%" cy="45%" r="70%"><stop offset="0" stop-color="{p["bg0"]}"/><stop offset="1" stop-color="{p["bg1"]}"/></radialGradient>',
       f'<radialGradient id="glow"><stop offset="0" stop-color="{p["red"]}" stop-opacity=".75"/><stop offset=".45" stop-color="{p["red"]}" stop-opacity=".22"/><stop offset="1" stop-color="{p["red"]}" stop-opacity="0"/></radialGradient>',
       f'<radialGradient id="glowm"><stop offset="0" stop-color="{p["mint"]}" stop-opacity=".45"/><stop offset="1" stop-color="{p["mint"]}" stop-opacity="0"/></radialGradient>',
       f'<linearGradient id="thread" x1="0" y1="1" x2="1" y2="0"><stop offset="0" stop-color="{p["mint"]}"/><stop offset=".55" stop-color="{p["amber"]}"/><stop offset="1" stop-color="{p["red"]}"/></linearGradient>',
       '</defs>']
    if bg: s.append(f'<rect width="{S}" height="{S}" fill="url(#bg)"/>')
    return s
def spokes(p,r=R+40,w=10):
    return [f'<line x1="{C}" y1="{C}" x2="{pt(r,a)[0]:.1f}" y2="{pt(r,a)[1]:.1f}" stroke="{p["strand"]}" stroke-width="{w}" stroke-linecap="round"/>' for a in ANG]
def node(p,q,col,r=30,ring=None):
    s=[]
    if ring: s.append(f'<circle cx="{q[0]:.1f}" cy="{q[1]:.1f}" r="{r*3.4}" fill="url(#{ring})"/>')
    s.append(f'<circle cx="{q[0]:.1f}" cy="{q[1]:.1f}" r="{r}" fill="{col}"/>')
    return s
def poly(pts,col,w): return f'<polyline points="{" ".join(f(q) for q in pts)}" fill="none" stroke="{col}" stroke-width="{w}" stroke-linejoin="round" stroke-linecap="round"/>'

def A(p):  # Orb web: rings light up from the core outward
    s=spokes(p)
    fr=[.30,.55,.78,1.0]; cols=[p['mint'],p['mint'],p['amber'],p['track']]; ws=[26,24,22,18]
    for fct,c,w in zip(fr,cols,ws):
        s.append(f'<polyline points="{oct(R*fct)}" fill="none" stroke="{c}" stroke-width="{w}" stroke-linejoin="round"/>')
    # lit prerequisite path outward
    path=[(C,C),pt(R*.30,-90),pt(R*.55,-45),pt(R*.78,-45),pt(R,0)]
    s.append(poly(path[3:],p['red'],22))
    s+=node(p,(C,C),p['mint'],34,'glowm')
    for q in path[1:3]: s+=node(p,q,p['mint'],26)
    s+=node(p,path[3],p['amber'],26)
    s+=node(p,path[4],p['red'],40,'glow')
    return s

def B(p):  # Spiral thread spun outward
    s=spokes(p,R+40,10)
    pts=[]; turns=3.25; n=int(8*turns)+1
    for i in range(n):
        a=-90+45*i; r=70+ (R-70)*i/(n-1)
        pts.append(pt(r,a))
    s.append(poly(pts,'url(#thread)',24))
    s+=node(p,(C,C),p['mint'],34,'glowm')
    s+=node(p,pts[-1],p['red'],42,'glow')
    return s

def Cc(p):  # Neural web: nodes on rings + lit prerequisite path
    s=spokes(p,R+40,8)
    for fct in [.36,.68,1.0]:
        s.append(f'<polyline points="{oct(R*fct)}" fill="none" stroke="{p["strand"]}" stroke-width="10" stroke-linejoin="round"/>')
    a1,b1,c1=pt(R*.36,-135),pt(R*.68,-90),pt(R,-45)
    a2,b2=pt(R*.36,45),pt(R*.68,90)
    s.append(poly([(C,C),a1,b1],p['mint'],22))
    s.append(poly([(C,C),a2],p['mint'],22))
    s.append(poly([a2,b2],p['amber'],14))
    s.append(poly([b1,c1],p['red'],22))
    s+=node(p,(C,C),p['mint'],36,'glowm')
    for q in [a1,b1,a2]: s+=node(p,q,p['mint'],28)
    s.append(f'<circle cx="{b2[0]:.1f}" cy="{b2[1]:.1f}" r="24" fill="{p["bg1"]}" stroke="{p["amber"]}" stroke-width="12"/>')
    s+=node(p,c1,p['red'],42,'glow')
    return s

def D(p):  # Web still being woven: each ring covers more of the circle than the next
    s=spokes(p,R+40,10)
    fr=[.28,.52,.76,1.0]; segs=[8,6,4,2]; cols=[p['mint'],p['mint'],p['amber'],p['red']]; ws=[26,24,22,22]
    for fct,n,c,w in zip(fr,segs,cols,ws):
        pts=[pt(R*fct,ANG[0]-45*k) for k in range(n+1)] if n<8 else [pt(R*fct,a) for a in ANG+[ANG[0]]]
        s.append(poly(pts,c,w))
    s+=node(p,(C,C),p['mint'],34,'glowm')
    s+=node(p,pt(R,ANG[0]-90),p['red'],40,'glow')
    return s

CON={'A':A,'B':B,'C':Cc,'D':D}
out=sys.argv[1]; os.makedirs(out,exist_ok=True)
for k,fn in CON.items():
    for var,p,bg in [('',PAL,True),('-dark',PAL,False),('-tinted',TINT,True)]:
        body=fn(p); svg="\n".join(head(p,bg)+body+['</svg>'])
        open(f"{out}/{k}{var}.svg","w").write(svg)
print("ok")
