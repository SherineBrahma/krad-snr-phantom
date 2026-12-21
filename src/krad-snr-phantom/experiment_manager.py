from pathlib import Path

import numpy as np
import torch
from einops import rearrange
from krad_snr import krad_snr
from termcolor import colored
from tqdm import tqdm
from utils import DynSENSE
from utils import add_gaussian_noise
from utils import generate_dyn_shepp_logan
from utils import generate_ktraj_rad
from utils import magnitude
from mrpro.data.traj_calculators import KTrajectoryRadial2D
from mrpro.data import KData, CsmData, KNoise
from mrpro.algorithms.reconstruction import DirectReconstruction
from mrpro.algorithms.reconstruction.IterativeSENSEReconstruction import IterativeSENSEReconstruction
import torch.nn.functional as F

import matplotlib.pyplot as plt

def kspace_corr_noise(kdata_shape, noise_covar, device='cuda'):
    """
    Generate correlated complex Gaussian noise in k-space using Cholesky decomposition.
    
    Args:
        kdata_shape (tuple): Input shape (nt, nc, 1, na, nr).
        noise_covar (Tensor): Channel covariance matrix (nc, nc).
        
    Returns:
        Tensor: Correlated noise (nt, nc, 1, na, nr) on same device as covar.
    """

    # Generating complex white noise
    kdata_shape = list(kdata_shape)
    kdata_shape[2] = 2
    noise_white = torch.randn(kdata_shape, device=device)
    noise_white = noise_white[:, :, 0:1, ...] + 1j*noise_white[:, :, 1:2, ...]
    noise_white = rearrange(noise_white, 'nt nc 1 na nr -> nt na nr nc 1')

    # Generating correlated noise
    L = torch.cholesky(noise_covar)
    L = rearrange(L, 'nc1 nc2 -> 1 1 1 nc1 nc2')
    noise_corr = torch.matmul(L, noise_white)
    noise_corr = rearrange(noise_corr, 'nt na nr nc 1 -> nt nc 1 na nr')

    return noise_corr

def create_mask(kdata: KData) -> torch.Tensor:
    """
    Create binary object mask from reconstruction for noise region identification.

    Uses RSS coil combination, thresholding mean image at 10% max value.

    Args:
        kdata (KData): Input k-space data.
        reconstruction (DirectReconstruction): Pre-initialized recon object.

    Returns:
        torch.Tensor: Binary mask (shape [nx, ny]; 1=object/signal, 0=background/noise).
    """
    
    reconstruction = DirectReconstruction(kdata, csm=None)
    recon_img = reconstruction(kdata)

    # RSS coil combination
    img_rss = recon_img.rss()
    img_rss_mean = img_rss.mean(0).squeeze()

    # Constructing object mask
    mask = img_rss_mean.clone()
    thres = mask.max() * 0.1
    mask[mask > thres] = 1
    mask[mask <= thres] = 0

    return mask

def compute_amr_snr(kdata: KData,
                    mask: torch.Tensor) -> tuple[float, torch.Tensor]:
    """
    Compute SNR using Actual Multiple Replica (AMR) approach for MRI reconstruction.

    Args:
        kdata (KData): Input k-space data.
        reconstruction (DirectReconstruction): Reconstruction function returning image object.
        mask (torch.Tensor): Binary mask for noise-only region (1=noise).

    Returns:
        tuple[float, torch.Tensor]: (global_snr_dB, pixelwise_snr_map)
    """

    # Calculating coil sensitivity maps
    nt, _, _, _, _ = kdata.shape
    nc_slc = int(0.8*nt)
    csm = CsmData.from_kdata_walsh(kdata)
    csm.data = csm.data[nc_slc].unsqueeze(0).repeat(nt,1,1,1,1)

    # Setting reconstruction method
    reconstruction = DirectReconstruction(kdata, csm=csm)
    
    # SNR map calculation
    img_recon = reconstruction(kdata)
    recon_mean = img_recon.data.mean(0).squeeze()
    recon_var = img_recon.data.var(0).squeeze()
    mag_map = recon_mean.abs()
    noise_map = recon_var.sqrt()
    snr_map = mag_map / noise_map

    # Global SNR calculation
    nx, ny = recon_mean.shape
    signal_power = (recon_mean.abs()**2).sum()/(nx*ny)
    noise_power = recon_var[mask==1].mean()
    global_snr = 10*torch.log10(signal_power / noise_power)

    return global_snr, snr_map, mag_map, noise_map

def compute_pseudo_snr(kdata: KData,
                       kdata_full: KData,
                       knoise: KNoise,
                       R: float,
                       osamp: float,
                       mask: torch.Tensor) -> tuple[float, torch.Tensor]:
    """
    Compute SNR using Pseudo Multiple Replica (Pseudo-SNR) approach for MRI reconstruction.
    Args:
        kdata (KData): Input k-space data.
        reconstruction (DirectReconstruction): Reconstruction function returning image object.
        mask (torch.Tensor): Binary mask for noise-only region (1=noise).

    Returns:
        tuple[float, torch.Tensor]: (global_snr_dB, pixelwise_snr_map)
    """
    # Calculating coil sensitivity maps
    csm = CsmData.from_kdata_walsh(kdata)
    csm_full = CsmData.from_kdata_walsh(kdata_full)

    # General specifications
    nsamp = 100
    nt, _, _, nx, ny = csm.shape
    _, nc, _, _, nr = kdata.shape

    # The noise prescan is acquired by the scanner in raw k-space. The older NUFFT
    # used here does not account for oversampling, so using the raw prescan
    # covariance directly would bias the simulated image noise by the sampling
    # factor. We scale the covariance by osamp**2 so the added
    # k-space noise yields the correct image-domain variance.
    noise_vec = rearrange(knoise.data, '1 nc 1 1 ni -> ni nc 1')
    noise_covar = (noise_vec @ noise_vec.transpose(1,2).conj()).mean(0)/2
    noise_covar = (osamp**2) * noise_covar

    # #############
    # # Calculate noise power
    # one_vec = torch.ones((12, 1), device=kdata.device, dtype=noise_covar.dtype)
    # knoise_power = (one_vec.transpose(-1,-2).conj() @ noise_covar @ one_vec).squeeze().real
    # ################

    # General initializations
    # Noise-only kdata
    kdata_noise_shape = kdata_full.data.shape
    kdata_noise = kdata_full.clone()
    kdata_noise_data = 0 * kdata_noise.data
    kdata_noise.header.recon_matrix.x, kdata_noise.header.recon_matrix.y = 256, 256
    # Noise corrupted kdata
    kdata_pmr = kdata.clone()
    kdata_pmr_data = kdata_pmr.data
    kdata_pmr.header.recon_matrix.x, kdata_pmr.header.recon_matrix.y = 256, 256
    # Intermediate variables
    kdata_shape = kdata.data.shape
    img_recon_sum = torch.zeros((nt, 1, 1, nx, ny), device=kdata.device, dtype=torch.complex64)
    img_recon_sqr_sum = torch.zeros((nt, 1, 1, nx, ny), device=kdata.device, dtype=torch.float32)
    noise_img_recon_sum = torch.zeros((nt, 1, 1, nx, ny), device=kdata.device, dtype=torch.complex64)
    noise_img_recon_sqr_sum = torch.zeros((nt, 1, 1, nx, ny), device=kdata.device, dtype=torch.float32)
    print('Compute Pseudo-SNR')
    with torch.no_grad():
        for i in range(nsamp):
            print(f'\n iteration: {i+1}')

            # Noise-only image
            # Generating correlated noise
            noise_corr = kspace_corr_noise(kdata_noise_shape, noise_covar)
            # Reconstruction
            kdata_noise.data = kdata_noise_data + noise_corr
            reconstruction = DirectReconstruction(kdata_noise, csm=csm_full)
            noise_img_recon = reconstruction(kdata_noise)
            # Calculating running sums
            noise_img_recon_sum += noise_img_recon.data
            noise_img_recon_sqr_sum += (noise_img_recon.data.conj() * noise_img_recon.data).real

            # Noise-corrupted image
            # Generating correlated noise
            noise_corr = kspace_corr_noise(kdata_shape, noise_covar)
            # Reconstruction
            kdata_pmr.data = kdata_pmr_data + noise_corr
            reconstruction = DirectReconstruction(kdata_pmr, csm=csm)
            img_recon = reconstruction(kdata_pmr)
            # Calculating running sums
            img_recon_sum += img_recon.data
            img_recon_sqr_sum += (img_recon.data.conj() * img_recon.data).real

    # Noise-corrupted image variance
    mean_noise_img = noise_img_recon_sum / nsamp
    mean_noise_img_sqr = noise_img_recon_sqr_sum / nsamp
    var_noise_img = mean_noise_img_sqr - (mean_noise_img.conj() * mean_noise_img).real

    # Calculate Magnitude
    reconstruction = DirectReconstruction(kdata, csm=csm)
    img_original = reconstruction(kdata)
    img_mag = img_original.data.abs()

    # Calculating Variance
    mean_img = img_recon_sum / nsamp
    mean_img_sqr = img_recon_sqr_sum / nsamp
    var_img = mean_img_sqr - (mean_img.conj() * mean_img).real

    # Calculating G-Factor map
    gfactor = (var_img.sqrt() / (var_noise_img.sqrt() * np.sqrt(R))).squeeze()

    # SNR map calculation
    mag_map = img_mag.squeeze()
    noise_map = var_img.sqrt().squeeze()
    snr_map = mag_map / noise_map
    
    # Global SNR calculation
    signal_power = (img_mag**2).sum((-1,-2)).squeeze()/(nx*ny)
    mask = rearrange(mask, 'nx ny -> 1 1 nx ny')
    noise_power = var_img[:, mask==1].mean(1)
    global_snr = 10*torch.log10(signal_power / noise_power)

    return global_snr, snr_map, mag_map, noise_map, gfactor

def compute_roi_snr(kdata: KData,
                    mask: torch.Tensor) -> tuple[float, torch.Tensor]:
    """
    Compute SNR using Pseudo Multiple Replica (Pseudo-SNR) approach for MRI reconstruction.
    Args:
        kdata (KData): Input k-space data.
        reconstruction (DirectReconstruction): Reconstruction function returning image object.
        mask (torch.Tensor): Binary mask for noise-only region (1=noise).

    Returns:
        tuple[float, torch.Tensor]: (global_snr_dB, pixelwise_snr_map)
    """

    # Calculating coil sensitivity maps
    csm = CsmData.from_kdata_walsh(kdata)

    # Reconstruction
    reconstruction = DirectReconstruction(kdata, csm=csm)
    img_recon = reconstruction(kdata)

    # ROI SNR calculation by extrating signal and noise regions
    # Signal extraction
    img_signal = mask * img_recon.data.clone()
    # Noise Extraction
    corner_size = 5
    img_corner = img_recon.data.clone()
    noise_bkg = torch.stack(
        (img_corner[:,:,:,:corner_size,:corner_size],
        img_corner[:,:,:,-corner_size:,:corner_size],
        img_corner[:,:,:,:corner_size,-corner_size:],
        img_corner[:,:,:,-corner_size:,-corner_size:])
        )
    # SNR Calculation
    signal_power = (img_signal.abs()**2).mean((-1,-2)).squeeze()
    noise_power = (noise_bkg.real.squeeze().var((0,-1,-2)) + noise_bkg.imag.squeeze().var((0,-1,-2)))/2
    global_snr = 10*torch.log10(signal_power / noise_power)

    return global_snr

def compute_krad_snr(kdata: KData,
                    osamp: float) -> tuple[float, torch.Tensor]:
    """
    Compute SNR using Pseudo Multiple Replica (Pseudo-SNR) approach for MRI reconstruction.
    Args:
        kdata (KData): Input k-space data.
        reconstruction (DirectReconstruction): Reconstruction function returning image object.
        mask (torch.Tensor): Binary mask for noise-only region (1=noise).

    Returns:
        tuple[float, torch.Tensor]: (global_snr_dB, pixelwise_snr_map)
    """

    # Reshaping tensors for compatibility
    # K-space data
    kdata_data = kdata.data
    kdata_data = torch.stack((kdata_data.real, kdata_data.imag))
    kdata_data = rearrange(kdata_data, 'ncplx nt nc 1 na nr -> 1 ncplx nc na nr nt')
    # K-space trajectory
    ktraj = torch.stack((kdata.traj.kx, kdata.traj.ky)).squeeze().unsqueeze(0)

    # Calculating SNR using krad method
    global_snr, _, _ = krad_snr(kdata_data, ktraj, osamp=osamp)

    return global_snr


def run_experiment(kdata, knoise, R, osamp) -> None:
    """
    Perform SNR simulation for the given set of parameters.

    Args:
        img (torch.Tensor): Input dynamic image (dim: nb, ncplx, nx, ny, nt).
                            Here, nb is batch size, ncplx is number of
                            complex channels, nx and ny are image dimensions,
                            and nt is the number of time frames.
        MROpt (DynSENSE): Forward operator (SENSE-based).
        ktraj (np.ndarray): k-space trajectory.
        nspokes (int): Number of spokes per frame.
        noise_mean (float): Mean of Gaussian noise to add.
        noise_std (float): Standard deviation of Gaussian noise to add.
        nbootstrap (int): Number of bootstrap trials.
        verbose (bool): Whether to print detailed results.

    Returns:
        SNR_boot (torch.Tensor): Bootstrapped SNR estimates (nbootstrap x nt).
        SNR_gnd (torch.Tensor): Ground-truth SNR values (nt,).
    """

    # Calculating Mask
    mask = create_mask(kdata)

    # Undersampling
    Na_usmpl = kdata.shape[-2]//R
    kdata_usmpl = kdata[:,:,:,:Na_usmpl,:].clone()

    # # Calculating coil sensitivity maps
    # csm = CsmData.from_kdata_walsh(kdata_usmpl)

    with torch.no_grad():
        # Actual multiple replica approach to estimate SNR
        global_snr_amr, snr_map_amr, mag_map_amr, noise_map_amr = compute_amr_snr(kdata_usmpl, mask)

        # Pseudo multiple replica approach to estimate SNR
        global_snr_pseudo, snr_map_pseudo, mag_map_pseudo, noise_map_pseudo, gfactor_pseudo = compute_pseudo_snr(kdata_usmpl, kdata, knoise, R, osamp, mask)

        # ROI approach to estimate SNR
        global_snr_roi = compute_roi_snr(kdata_usmpl, mask)

        # # Krad approach to estimate SNR
        global_snr_krad = compute_krad_snr(kdata_usmpl, osamp)

    # ******************* From here *******************
    snr_results = {}
    # Actual Multiple Replica Approach
    snr_results["amr"] = {}
    snr_results["amr"]["global_snr_amr"] = global_snr_amr
    snr_results["amr"]["snr_map_amr"] = snr_map_amr
    snr_results["amr"]["mag_map_amr"] = mag_map_amr
    snr_results["amr"]["noise_map_amr"] = noise_map_amr
    # Pseudo Multiple Replica Approach
    snr_results["pseudo"] = {}
    snr_results["pseudo"]["global_snr_pseudo"] = global_snr_pseudo
    snr_results["pseudo"]["snr_map_pseudo"] = snr_map_pseudo
    snr_results["pseudo"]["mag_map_pseudo"] = mag_map_pseudo
    snr_results["pseudo"]["noise_map_pseudo"] = noise_map_pseudo
    snr_results["pseudo"]["gfactor_pseudo"] = gfactor_pseudo
    # ROI approach
    snr_results["roi"] = {}
    snr_results["roi"]["global_snr_roi"] = global_snr_roi
    # Krad approach
    snr_results["krad"] = {}
    snr_results["krad"]["global_snr_krad"] = global_snr_krad
    # ******************* Till here *******************

    return snr_results


def run_experiment_batch(cfg) -> None:
    """
    Run a batch of SNR simulations across different number of spokes and
    noise settings.

    Args:
        cfg (dict): Configuration dictionary specifying simulation parameters.
    """

    # Unpacking configuration
    # nr = cfg["nr"]
    # nt = cfg["nt"]
    # nspokes_array = cfg["nspokes_array"]
    # noise_std_list = cfg["noise_std_list"]
    # nbootstrap = cfg["nbootstrap"]
    
    r_vec = cfg["acceleration_factor"]
    device = cfg["device"]
    osamp = cfg["osmpl_fact"]
    fov_x, fov_y = 256, 256

    # Loading MR data
    # Tell mrpro the type of trajectory
    trajectory = KTrajectoryRadial2D()

    # Load in the Data from the ISMRMRD file
    filename = "/home/sherine/krad-snr-phantom/data/phantom_data.mrd"
    knoise = KNoise.from_file(filename).to(device)
    kdata = KData.from_file(filename, trajectory).to(device)
    kdata.header.recon_matrix.x, kdata.header.recon_matrix.y = fov_x, fov_y
    nt, _, _, _, _ = kdata.shape
    nusamp = r_vec.__len__()

    # Constructing place holders
    global_snr = torch.zeros((nusamp, 4, nt), device='cpu')
    snr_map = torch.zeros((nusamp, 2, nt, fov_x, fov_y), device='cpu')
    noise_map = torch.zeros((nusamp, 2, nt, fov_x, fov_y), device='cpu')
    mag_map = torch.zeros((nusamp, 2, nt, fov_x, fov_y), device='cpu')
    gfactor = torch.zeros((nusamp, nt, fov_x, fov_y), device='cpu')
    temp_global_snr_amr = torch.zeros(nt, device=device)
    temp_mag_map_amr = torch.zeros((nt, fov_x, fov_y), device=device)
    temp_noise_map_amr = torch.zeros((nt, fov_x, fov_y), device=device)
    temp_snr_map_amr = torch.zeros((nt, fov_x, fov_y), device=device)

    # Loop over all configurations
    for i, R in enumerate(r_vec):
        print(f'\n Undersampling factor: {R}')
        
        # Run single experiment
        snr_results = run_experiment(kdata, knoise, R, osamp)

        # Pre-processing before storing

        # global SNR
        temp_global_snr_amr[0] = snr_results["amr"]["global_snr_amr"]
        global_snr_stack = torch.stack((temp_global_snr_amr,  
                                        snr_results["pseudo"]["global_snr_pseudo"],
                                        snr_results["roi"]["global_snr_roi"],
                                        snr_results["krad"]["global_snr_krad"]))
        # Magnitude map
        temp_mag_map_amr[0] = snr_results["amr"]["mag_map_amr"]
        mag_map_stack = torch.stack((temp_mag_map_amr,
                                     snr_results["pseudo"]["mag_map_pseudo"]))
        # Noise map
        temp_noise_map_amr[0] = snr_results["amr"]["noise_map_amr"]
        noise_map_stack = torch.stack((temp_noise_map_amr,
                                       snr_results["pseudo"]["noise_map_pseudo"]))
        # SNR map
        temp_snr_map_amr[0] = snr_results["amr"]["snr_map_amr"]
        snr_map_stack = torch.stack((temp_snr_map_amr,
                                     snr_results["pseudo"]["snr_map_pseudo"]))
        # Gfactor map
        gfactor_stack = snr_results["pseudo"]["gfactor_pseudo"]
        

        # Store Results
        global_snr[i] = global_snr_stack.cpu()
        mag_map[i] = mag_map_stack.cpu()
        noise_map[i] = noise_map_stack.cpu()
        snr_map[i] = snr_map_stack.cpu()
        gfactor[i] = gfactor_stack.cpu()

    # Save arrays
    save_path = str(Path(__file__).resolve().parent.parent.parent / "results")
    Path(save_path).mkdir(parents=True, exist_ok=True)
    np.save(Path.joinpath(Path(save_path), "global_snr.npy"), global_snr)
    np.save(Path.joinpath(Path(save_path), "mag_map.npy"), mag_map)
    np.save(Path.joinpath(Path(save_path), "noise_map.npy"), noise_map)
    np.save(Path.joinpath(Path(save_path), "snr_map.npy"), snr_map)
    np.save(Path.joinpath(Path(save_path), "gfactor.npy"), gfactor)
