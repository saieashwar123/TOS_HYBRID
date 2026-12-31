import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from tos_lib import *
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':200,'savefig.bbox':'tight'})
def make_data_figures(V, pf, Y, G, F='figures/'):

    # Fig: mask montage
    i=0; fr=[0,3,6,9,12,15,18,21,24]
    fig,ax=plt.subplots(1,9,figsize=(13,1.8))
    for a,t in zip(ax,fr): a.imshow(V[i,:,:,t],cmap='gray'); a.set_title(f'frame {t+1}'); a.axis('off')
    plt.suptitle(f'Cine LV myocardium mask sequence (slice 1, subject {G[i]})',y=1.08); plt.savefig(F+'fig_mask_sequence.png'); plt.close()
    # Fig: TOS curves
    fig,ax=plt.subplots(1,2,figsize=(12,3.8))
    for k in [0,10,40,70,100]: ax[0].plot(Y[k],lw=1.4,label=f'slice {k+1}')
    m,s=Y.mean(0),Y.std(0); ax[0].plot(m,'k--',lw=2,label='population mean'); ax[0].fill_between(range(126),m-s,m+s,color='grey',alpha=.2,label='±1 SD')
    ax[0].set_xlabel('Circumferential sector index (1–126)'); ax[0].set_ylabel('ToS (ms)'); ax[0].legend(fontsize=8,ncol=2); ax[0].set_title('(a) Example ToS curves')
    ax[1].hist(Y.ravel(),bins=50,color='#3a6ea5'); ax[1].axvline(17,color='r',ls='--'); ax[1].set_xlabel('ToS (ms)'); ax[1].set_ylabel('Count (sector values)')
    ax[1].set_title(f'(b) Distribution: {np.mean(Y<=17.01)*100:.1f}% of values at 17 ms floor')
    plt.savefig(F+'fig_tos_distribution.png'); plt.close()
    # Fig: slices per subject
    import collections; cnt=collections.Counter(G); ks=sorted(cnt,key=lambda k:-cnt[k])
    fig,ax=plt.subplots(figsize=(11,3)); ax.bar(range(len(ks)),[cnt[k] for k in ks],color='#5b8c5a')
    ax.set_xticks(range(len(ks))); ax.set_xticklabels(ks,rotation=70,fontsize=7); ax.set_ylabel('Slices'); ax.set_title(f'128 short-axis slices come from {len(ks)} subjects')
    plt.savefig(F+'fig_slices_per_subject.png'); plt.close()
    # Fig: input scaling
    orig=V[0]/255.0
    fig,ax=plt.subplots(1,3,figsize=(11,3.2))
    ax[0].imshow(V[0,:,:,0],cmap='gray',vmin=0,vmax=1); ax[0].set_title('Corrected input (0/1)'); ax[0].axis('off')
    ax[1].imshow(orig[:,:,0],cmap='gray',vmin=0,vmax=1); ax[1].set_title('Original input (÷255) on [0,1] scale'); ax[1].axis('off')
    ax[2].bar(['corrected','original ÷255'],[1.0,1/255],color=['#3a6ea5','#c0504d']); ax[2].set_yscale('log'); ax[2].set_ylabel('max pixel value (log)'); ax[2].set_title('Dynamic range of network input')
    plt.subplots_adjust(wspace=0.45); plt.savefig(F+'fig_input_scaling.png'); plt.close()
    # Fig: polar representation
    rs=relative_strain(pf)
    fig,ax=plt.subplots(1,3,figsize=(14,3.6))
    from scipy.ndimage import center_of_mass
    cy,cx=center_of_mass(V[i,:,:,0]); ax[0].imshow(V[i,:,:,0],cmap='gray')
    for k in range(0,126,9):
        a=2*np.pi*k/126; ax[0].plot([cx,cx+35*np.cos(a)],[cy,cy-35*np.sin(a)],'c-',lw=.5)
    ax[0].plot(cx,cy,'r+'); ax[0].set_title('(a) Polar sectors about LV centroid'); ax[0].axis('off')
    im=ax[1].imshow(np.roll(rs[i,:,:,0],60,0),aspect='auto',cmap='RdBu_r',vmin=-1,vmax=1); ax[1].set_xlabel('Frame'); ax[1].set_ylabel('Sector (aligned)'); ax[1].set_title('(b) Relative wall thickening'); plt.colorbar(im,ax=ax[1])
    im=ax[2].imshow(np.roll(rs[i,:,:,1],60,0),aspect='auto',cmap='RdBu_r',vmin=-.4,vmax=.4); ax[2].set_xlabel('Frame'); ax[2].set_title('(c) Inward mid-wall displacement'); plt.colorbar(im,ax=ax[2])
    plt.savefig(F+'fig_polar_representation.png'); plt.close()


if __name__=='__main__':
    import sys; c=np.load(sys.argv[1],allow_pickle=True); make_data_figures(c['V'],c['pf'],c['Y'],c['G'])
