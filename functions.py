import hcipy as hc
import matplotlib.pyplot as plt
import numpy as np


def imshow_waveplate_effect(wavefront_in, waveplate):
    '''
    Show the effect that a waveplate has on the Jones vector of an incoming wavefront.
    In: 
        wavefront_in: a polarized HCIPy wavefront
        waveplate: a HCIPy LinearRetarder object, like HalfWaveplate or QuarterWaveplate
    '''
    wavefront_out = waveplate(wavefront_in)

    fig, axes = plt.subplots(2,4, figsize=(8,4))

    I_max = wavefront_in.I.max()
    for ax in axes:
        for a in ax:
            a.axis('off')
    
    axes[0,0].set_title('I')
    ax = hc.imshow_field(wavefront_in.I, cmap='inferno', ax=axes[0,0])
    fig.colorbar(ax, fraction=0.046, pad=0.04)
    
    axes[0,1].set_title('Q')
    ax = hc.imshow_field(wavefront_in.Q, cmap='RdBu', vmin=-I_max, vmax=I_max, ax=axes[0,1])
    fig.colorbar(ax, fraction=0.046, pad=0.04)

    axes[1,0].set_title('U')
    ax = hc.imshow_field(wavefront_in.U, cmap='RdBu', vmin=-I_max, vmax=I_max, ax=axes[1,0])
    fig.colorbar(ax, fraction=0.046, pad=0.04)
    
    axes[1,1].set_title('V')
    ax = hc.imshow_field(wavefront_in.V, cmap='RdBu', vmin=-I_max, vmax=I_max, ax=axes[1,1])
    fig.colorbar(ax, fraction=0.046, pad=0.04)


    axes[0,2].set_title('I')
    ax = hc.imshow_field(wavefront_out.I, cmap='inferno', ax=axes[0,2])
    fig.colorbar(ax, fraction=0.046, pad=0.04)
    
    axes[0,3].set_title('Q')
    ax = hc.imshow_field(wavefront_out.Q, cmap='RdBu', vmin=-I_max, vmax=I_max, ax=axes[0,3])
    fig.colorbar(ax, fraction=0.046, pad=0.04)
    
    axes[1,2].set_title('U')
    ax = hc.imshow_field(wavefront_out.U, cmap='RdBu', vmin=-I_max, vmax=I_max, ax=axes[1,2])
    fig.colorbar(ax, fraction=0.046, pad=0.04)
    
    axes[1,3].set_title('V')
    ax = hc.imshow_field(wavefront_out.V, cmap='RdBu', vmin=-I_max, vmax=I_max, ax=axes[1,3])
    fig.colorbar(ax, fraction=0.046, pad=0.04)

    fig.suptitle(f"Wavefront before and after {waveplate.__class__.__name__} with fast axis orientation {np.round(waveplate.fast_axis_orientation/np.pi,3)}pi")

    plt.show()


def imshow_stokes_vector(wavefront, title=""):
    I_max = wavefront.I.max()

    plt.subplot(2, 2, 1)
    plt.title('I')
    hc.imshow_field(wavefront.I, cmap='inferno')
    plt.colorbar()

    plt.subplot(2, 2, 2)
    plt.title('Q')
    hc.imshow_field(wavefront.Q, cmap='RdBu', vmin=-I_max, vmax=I_max)
    plt.colorbar()

    plt.subplot(2, 2, 3)
    plt.title('U')
    hc.imshow_field(wavefront.U, cmap='RdBu', vmin=-I_max, vmax=I_max)
    plt.colorbar()

    plt.subplot(2, 2, 4)
    plt.title('V')
    hc.imshow_field(wavefront.V, cmap='RdBu', vmin=-I_max, vmax=I_max)
    plt.colorbar()

    plt.suptitle(title)
    plt.show()


def imshow_intensity_and_phase_oud(wf, title=""):
    '''
    Niet getest voor partially polarized light
    '''
    if wf.is_partially_polarized:
        print("jsyk this might not work for a partially polarized wavefront")
    
    ncols = 2
    if wf.is_polarized:
        ncols = 3
    
    fig, axes = plt.subplots(ncols=ncols)

    axes[0].set_title('log(Intensity)')
    ax = hc.imshow_field(np.log10(wf.intensity), vmin=-5, vmax=0, cmap='inferno', ax=axes[0])
    fig.colorbar(ax, fraction=0.046, pad=0.04)
    
    if wf.is_polarized:
        axes[1].set_title('Phase (1)')
        axes[2].set_title('Phase (2)')
        ax = hc.imshow_field(wf.phase[0], cmap='RdBu', ax=axes[1])
        fig.colorbar(ax, fraction=0.046, pad=0.04)
        ax = hc.imshow_field(wf.phase[1], cmap='RdBu', ax=axes[2])
        fig.colorbar(ax, fraction=0.046, pad=0.04)
    else:
        axes[1].set_title('Phase')
        ax = hc.imshow_field(wf.phase, cmap='RdBu', ax=axes[1])
        fig.colorbar(ax, fraction=0.046, pad=0.04)

    plt.suptitle(title)
    plt.show()



def imshow_intensity_and_phase(wf, title="", filename=None):
    '''
    Niet getest voor partially polarized light
    '''
    if wf.is_partially_polarized:
        print("jsyk this might not work for a partially polarized wavefront")
    
    ncols = 2
    if wf.is_polarized:
        ncols = 3
    
    plt.subplot(1,ncols, 1)
    plt.title('log(Intensity)')
    hc.imshow_field(np.log10(wf.intensity), cmap='inferno')
    plt.colorbar()

    if wf.is_polarized:
        plt.subplot(1,ncols, 2)
        plt.title('Phase (1)')
        hc.imshow_field(wf.phase[0], vmin=-np.pi, vmax=np.pi, cmap='RdBu')
        plt.colorbar()

        plt.subplot(1,ncols,3)
        plt.title('Phase (2)')
        hc.imshow_field(wf.phase[1], vmin=-np.pi, vmax=np.pi, cmap='RdBu')
        plt.colorbar()
    else:
        plt.subplot(1,ncols, 2)
        plt.title('Phase')
        hc.imshow_field(wf.phase, vmin=-np.pi, vmax=np.pi, cmap='RdBu')
        plt.colorbar()

    plt.suptitle(title)
    if filename:
        plt.savefig(filename)
    plt.show()