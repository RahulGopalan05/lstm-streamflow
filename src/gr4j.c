/* GR4J (Perrin et al., 2003), daily. Compiled on demand by hydro.py; checked against a pure-Python version in tests. */
#include <math.h>
static double s1(double t,double x){return t<=0?0:(t<x?pow(t/x,2.5):1);}
static double s2(double t,double x){return t<=0?0:(t<=x?.5*pow(t/x,2.5):(t<2*x?1-.5*pow(2-t/x,2.5):1));}
typedef struct{double S,R,u[24],v[44];}St;
static double step(St*z,double P,double E,double x1,double x2,double x3,int n1,int n2,const double*a,const double*b,double*aet,double*exch){
 double Pn=P>E?P-E:0,En=E>P?E-P:0,Ps=0,Es=0,r=z->S/x1,w;
 if(Pn>0){w=tanh(fmin(Pn/x1,13));Ps=x1*(1-r*r)*w/(1+r*w);}
 if(En>0){w=tanh(fmin(En/x1,13));Es=z->S*(2-r)*w/(1+(1-r)*w);}
 z->S+=Ps-Es; if(z->S<0)z->S=0;
 double q=4./9*z->S/x1;q*=q;double pc=z->S*(1-1/sqrt(sqrt(1+q*q)));z->S-=pc;
 double Pr=pc+Pn-Ps;
 for(int j=0;j<n1;j++)z->u[j]=(j<n1-1?z->u[j+1]:0)+a[j]*.9*Pr;   /* queue moves TOWARDS the outlet */
 for(int j=0;j<n2;j++)z->v[j]=(j<n2-1?z->v[j+1]:0)+b[j]*.1*Pr;
 double F=x2*pow(z->R/x3,3.5),R0=z->R+z->u[0],R1=R0+F;if(R1<0)R1=0;
 q=R1/x3;q*=q;double Qr=R1*(1-1/sqrt(sqrt(1+q*q)));z->R=R1-Qr;
 double Qd=z->v[0]+F;if(Qd<0)Qd=0;
 if(aet)*aet=Es+(P<E?P:E); if(exch)*exch=(R1-R0)+(Qd-z->v[0]);
 return Qr+Qd;}
/* out: Q,S,R,Q0 (Q0[t]= forecast for day t issued at end of t-1 with zero rain), aet, exch. Any but Q may be NULL */
void gr4j(const double*P,const double*E,const double*Ec,int n,const double*p,double*Q,double*S,double*R,double*Q0,double*aet,double*ex,double*uhleft){
 double x1=p[0],x2=p[1],x3=p[2],x4=p[3],a[24],b[44];int n1=ceil(x4),n2=ceil(2*x4);
 for(int j=0;j<n1;j++)a[j]=s1(j+1,x4)-s1(j,x4);for(int j=0;j<n2;j++)b[j]=s2(j+1,x4)-s2(j,x4);
 St z={0};z.S=.6*x1;z.R=.7*x3;
 for(int t=0;t<n;t++){
  if(Q0){St c=z;Q0[t]=step(&c,0,Ec[t],x1,x2,x3,n1,n2,a,b,0,0);}
  Q[t]=step(&z,P[t],E[t],x1,x2,x3,n1,n2,a,b,aet?aet+t:0,ex?ex+t:0);
  if(S)S[t]=z.S;if(R)R[t]=z.R;}
 if(uhleft){double s=0;for(int j=1;j<n1;j++)s+=z.u[j];for(int j=1;j<n2;j++)s+=z.v[j];*uhleft=s;}}
/* 0.5*NSE(Q)+0.5*NSE(log(Q+eps)) over [i0,i1), NaN obs skipped */
double score(const double*P,const double*E,int i1,int i0,const double*p,const double*o,double eps,double*Q){
 gr4j(P,E,0,i1,p,Q,0,0,0,0,0,0);double m=0,l=0;int k=0;
 for(int t=i0;t<i1;t++)if(!isnan(o[t])){m+=o[t];l+=log(o[t]+eps);k++;}m/=k;l/=k;
 double a=0,b=0,c=0,d=0;for(int t=i0;t<i1;t++)if(!isnan(o[t])){double e=o[t]-Q[t];a+=e*e;e=o[t]-m;b+=e*e;double lo=log(o[t]+eps);e=lo-log(Q[t]+eps);c+=e*e;e=lo-l;d+=e*e;}
 return .5*(1-a/b)+.5*(1-c/d);}
