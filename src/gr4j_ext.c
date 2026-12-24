/* GR4J forecasts at longer lead times: out[t] = flow on day t, issued at the end of day t-lead, with zero rain in between. */
#include "gr4j.c"
void gr4j_lead(const double*P,const double*E,const double*Ec,int n,const double*p,int lead,double*out){
 double x1=p[0],x2=p[1],x3=p[2],x4=p[3],a[24],b[44];int n1=ceil(x4),n2=ceil(2*x4);
 for(int j=0;j<n1;j++)a[j]=s1(j+1,x4)-s1(j,x4);for(int j=0;j<n2;j++)b[j]=s2(j+1,x4)-s2(j,x4);
 St z={0};z.S=.6*x1;z.R=.7*x3;for(int t=0;t<n;t++)out[t]=NAN;
 for(int t=0;t<n;t++){                       /* z = state at the end of day t-1 */
  int d=t+lead-1;if(d<n){St c=z;double q=0;for(int k=t;k<=d;k++)q=step(&c,0,Ec[k],x1,x2,x3,n1,n2,a,b,0,0);out[d]=q;}
  step(&z,P[t],E[t],x1,x2,x3,n1,n2,a,b,0,0);}}
