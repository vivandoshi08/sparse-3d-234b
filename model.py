import numpy,scipy.ndimage as n
x,y,z=numpy.indices([24]*3)
d=s[(x+y)//2-6*z//5+28,x-y+24]
r=d-x-y
b=r==1
g=lambda i,a=b:n.gaussian_filter(a+a[:,::-1]+0.,i)**.5
j=5*g(3)
h=b|(g(.8)+g((4,0,4))+g((4,4,0))*(1+j*j)-j*g(.8,v:=d>r*d)>.37)>v