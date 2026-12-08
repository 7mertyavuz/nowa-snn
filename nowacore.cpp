// NOW-A — nowacore: C++ e-prop çekirdeği (pybind11 + zero-copy + OpenMP).
// e-prop'un TAMAMI C++'ta. Batch boyutunda paralel: her thread bir trajektoriyi
// baştan sona işler (b'ler bağımsız), thread-local gradyan -> reduce.
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <vector>
#include <cmath>
#include <cstring>
#ifdef _OPENMP
#include <omp.h>
#endif
namespace py = pybind11;

// --- NOW-A dual-pipeline hedef secimi (B5; bkz. hw/target_config.py) ---------
// Hat A (C++): float (TARGET_CPU, VARSAYILAN) vs asimetrik sabit-nokta (TARGET_FPGA).
// Akida (Hat B) bir C++ derleme hedefi DEGIL -> burada YOK; MetaTF (hw/akida) kullanir.
// KRITIK: hicbir makro verilmezse TARGET_CPU secilir; float compute yolu (asagidaki
// double cekirdek) DEGISMEZ -> float derleme BIT-AYNI kalir. TARGET_FPGA yalniz derleme
// hedefini/etiketini secer; sabit-nokta alcaltma (ap_fixed W8/V16/decay18) HLS tarafinin
// (Faz 2) isi olup bu cekirdegin double matematigini bozmaz.
#if defined(TARGET_FPGA) && defined(TARGET_CPU)
#  error "TARGET_CPU ve TARGET_FPGA ayni anda tanimlanamaz (tek hedef secin)."
#endif
#if !defined(TARGET_FPGA) && !defined(TARGET_CPU)
#  define TARGET_CPU 1          // varsayilan: float oracle yolu
#endif
#if defined(TARGET_FPGA)
#  define NOWA_TARGET_NAME "TARGET_FPGA"
#  define NOWA_NUMERIC     "fixed(HLS: W8/V16/decay18)"
#else
#  define NOWA_TARGET_NAME "TARGET_CPU"
#  define NOWA_NUMERIC     "float64"
#endif
// -----------------------------------------------------------------------------

static inline double relu(double x){ return x>0.0?x:0.0; }

class EpropNet {
public:
  int n_in,n,n_out,npre;
  double alpha,kappa,thr,gamma,lr,reg,target_rate;
  long t_adam=0;
  std::vector<double> W,Wo,mW,vW,mO,vO;

  EpropNet(int ni,int nr,int no,double a,double k,double th,double g,
           double l,double rg,double tr)
   : n_in(ni),n(nr),n_out(no),npre(ni+nr),alpha(a),kappa(k),thr(th),
     gamma(g),lr(l),reg(rg),target_rate(tr){
    W.assign((size_t)n*npre,0.0); Wo.assign((size_t)n_out*n,0.0);
    mW.assign(W.size(),0.0); vW.assign(W.size(),0.0);
    mO.assign(Wo.size(),0.0); vO.assign(Wo.size(),0.0);
  }
  void set_W(py::array_t<double,py::array::c_style|py::array::forcecast> a){
    auto b=a.request(); std::memcpy(W.data(),b.ptr,W.size()*sizeof(double)); }
  void set_Wout(py::array_t<double,py::array::c_style|py::array::forcecast> a){
    auto b=a.request(); std::memcpy(Wo.data(),b.ptr,Wo.size()*sizeof(double)); }
  py::array_t<double> get_W(){
    return py::array_t<double>({n,npre},
      {(py::ssize_t)(npre*sizeof(double)),(py::ssize_t)sizeof(double)},
      W.data(),py::cast(this)); }

  void adam(std::vector<double>& w,std::vector<double>& g,
            std::vector<double>& m,std::vector<double>& v){
    const double b1=0.9,b2=0.999,eps=1e-8;
    double c1=1.0-std::pow(b1,(double)t_adam),c2=1.0-std::pow(b2,(double)t_adam);
    for(size_t i=0;i<w.size();++i){
      m[i]=b1*m[i]+(1-b1)*g[i]; v[i]=b2*v[i]+(1-b2)*g[i]*g[i];
      w[i]-=lr*(m[i]/c1)/(std::sqrt(v[i]/c2)+eps);
    }
  }

  double run_epoch(py::array_t<double,py::array::c_style|py::array::forcecast> X,
                   py::array_t<double,py::array::c_style|py::array::forcecast> target,
                   py::array_t<double,py::array::c_style|py::array::forcecast> dec,
                   bool learn){
    auto bx=X.request(); int B=bx.shape[0],T=bx.shape[1];
    const double* Xp=(const double*)bx.ptr;
    const double* Tp=(const double*)target.request().ptr;
    const double* Dp=(const double*)dec.request().ptr;
    std::vector<double> yacc((size_t)B*n_out,0.0);
    std::vector<double> dW(W.size(),0.0), dWo(Wo.size(),0.0);
    long nsp_total=0;

    #pragma omp parallel
    {
      std::vector<double> v(n),z(n),znew(n),psi(n),y(n_out),zbar(npre),
        fe((size_t)n*npre),zbo(n),err(n_out);
      std::vector<double> dWl(W.size(),0.0),dWol(Wo.size(),0.0);
      long nsp_l=0;
      #pragma omp for schedule(static)
      for(int b=0;b<B;++b){
        std::fill(v.begin(),v.end(),0.0); std::fill(z.begin(),z.end(),0.0);
        std::fill(y.begin(),y.end(),0.0); std::fill(zbar.begin(),zbar.end(),0.0);
        std::fill(fe.begin(),fe.end(),0.0); std::fill(zbo.begin(),zbo.end(),0.0);
        for(int t=0;t<T;++t){
          double m=Dp[t];
          const double* xb=Xp+((size_t)(b*T+t))*n_in;
          for(int j=0;j<n;++j){
            const double* Wj=&W[(size_t)j*npre]; double I=0.0;
            for(int i=0;i<n_in;++i) I+=xb[i]*Wj[i];
            for(int i=0;i<n;++i)    I+=z[i]*Wj[n_in+i];
            v[j]=alpha*v[j]+I - z[j]*thr;
          }
          for(int i=0;i<n_in;++i) zbar[i]=alpha*zbar[i]+xb[i];
          for(int i=0;i<n;++i)    zbar[n_in+i]=alpha*zbar[n_in+i]+z[i];
          for(int j=0;j<n;++j){
            double vv=v[j]; znew[j]=(vv>thr)?1.0:0.0; nsp_l+=(long)znew[j];
            psi[j]=(gamma/thr)*relu(1.0-std::fabs(vv-thr)/thr);
          }
          for(int j=0;j<n;++j){
            double pj=psi[j]; double* fej=&fe[(size_t)j*npre];
            for(int i=0;i<npre;++i) fej[i]=kappa*fej[i]+pj*zbar[i];
          }
          for(int k=0;k<n_out;++k){
            double acc=0.0; const double* Wok=&Wo[(size_t)k*n];
            for(int j=0;j<n;++j) acc+=znew[j]*Wok[j];
            y[k]=kappa*y[k]+acc;
          }
          for(int k=0;k<n_out;++k){
            double e=(y[k]-Tp[(size_t)b*n_out+k])*m; err[k]=e;
            if(m>0.0) yacc[(size_t)b*n_out+k]+=y[k];
          }
          if(learn){
            for(int j=0;j<n;++j){
              double L=0.0;
              for(int k=0;k<n_out;++k) L+=err[k]*Wo[(size_t)k*n+j];
              double* dWj=&dWl[(size_t)j*npre]; const double* fej=&fe[(size_t)j*npre];
              for(int i=0;i<npre;++i) dWj[i]+=L*fej[i];
            }
            for(int j=0;j<n;++j) zbo[j]=kappa*zbo[j]+znew[j];
            for(int k=0;k<n_out;++k){
              double e=err[k]; double* dWok=&dWol[(size_t)k*n];
              for(int j=0;j<n;++j) dWok[j]+=e*zbo[j];
            }
          }
          for(int j=0;j<n;++j) z[j]=znew[j];
        }
      }
      #pragma omp critical
      {
        for(size_t i=0;i<dW.size();++i) dW[i]+=dWl[i];
        for(size_t i=0;i<dWo.size();++i) dWo[i]+=dWol[i];
        nsp_total+=nsp_l;
      }
    }
    if(learn){
      double invB=1.0/B;
      for(auto& x:dW) x*=invB; for(auto& x:dWo) x*=invB;
      double rate=(double)nsp_total/((double)T*n*B);
      if(reg>0.0){ double add=reg*(rate-target_rate); for(auto& x:dW) x+=add; }
      for(int j=0;j<n;++j) dW[(size_t)j*npre+n_in+j]=0.0;
      ++t_adam; adam(W,dW,mW,vW); adam(Wo,dWo,mO,vO);
    }
    int correct=0;
    for(int b=0;b<B;++b){
      int pa=0,ta=0; double pm=-1e300,tm=-1e300;
      for(int k=0;k<n_out;++k){
        double yv=yacc[(size_t)b*n_out+k], tv=Tp[(size_t)b*n_out+k];
        if(yv>pm){pm=yv;pa=k;} if(tv>tm){tm=tv;ta=k;}
      }
      if(pa==ta) ++correct;
    }
    return (double)correct/B;
  }
};

PYBIND11_MODULE(nowacore,m){
  m.doc()="NOW-A C++ e-prop çekirdeği (zero-copy + OpenMP)";
  // Dual-pipeline hedefi (B5): Python tarafi (hw/target_config) capraz-dogrular.
  m.attr("TARGET")  = NOWA_TARGET_NAME;   // TARGET_CPU (varsayilan) | TARGET_FPGA
  m.attr("NUMERIC") = NOWA_NUMERIC;
  py::class_<EpropNet>(m,"EpropNet")
    .def(py::init<int,int,int,double,double,double,double,double,double,double>(),
      py::arg("n_in"),py::arg("n_rec"),py::arg("n_out"),py::arg("alpha"),
      py::arg("kappa"),py::arg("thr"),py::arg("gamma"),py::arg("lr"),
      py::arg("reg")=0.0,py::arg("target_rate")=0.1)
    .def("set_W",&EpropNet::set_W).def("set_Wout",&EpropNet::set_Wout)
    .def("get_W",&EpropNet::get_W)
    .def("run_epoch",&EpropNet::run_epoch,py::arg("X"),py::arg("target"),
         py::arg("dec"),py::arg("learn")=true);
}
