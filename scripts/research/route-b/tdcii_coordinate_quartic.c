/* Finite four-ray contractions with separated scalar arithmetic envelopes. */
#include <float.h>
#include <math.h>
#include <stddef.h>

void tdcii_coordinate_quartic(size_t n,
    const double *restrict c, const double *restrict s,
    const double *restrict ec, const double *restrict es,
    double *restrict result, double *restrict result_radius,
    double *restrict c2, double *restrict s2, double *restrict cs,
    double *restrict rc, double *restrict rs, double *restrict re)
{
    const double u=DBL_EPSILON*.5;
    const double tiny=0x0.0000000000001p-1022;
    const double guard=1.+64.*u;
    for (size_t i=0;i<n;++i) {
        double a=c[i]*c[i], b=s[i]*s[i], d=c[i]*s[i];
        double ea=guard*(ec[i]*(2.*fabs(c[i])+ec[i])+3.*u*a+16.*tiny);
        double eb=guard*(es[i]*(2.*fabs(s[i])+es[i])+3.*u*b+16.*tiny);
        double ed=guard*(fabs(c[i])*es[i]+fabs(s[i])*ec[i]+
                         ec[i]*es[i]+3.*u*fabs(d)+16.*tiny);
        double mid=.375*(a+b)*(a+b);
        double radius=guard*(.375*(ea+eb)*(2.*(a+b)+ea+eb)+
                             16.*u*mid+128.*tiny);
        c2[i]=a; s2[i]=b; cs[i]=d;
        rc[i]=ea; rs[i]=eb; re[i]=ed;
        result[i]=mid; result_radius[i]=radius;
    }
}
