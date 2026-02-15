import torch
from einops import rearrange
from utils import add_gaussian_noise
from utils import magnitude

def kspace_corr_noise(kdata_shape, noise_covar):
    """
    Generate correlated complex Gaussian noise in k-space using Cholesky decomposition.
    
    Args: [CORRECT THIS LATER]
        kdata_shape (tuple): Input shape (nt, nc, 1, na, nr).
        noise_covar (Tensor): Channel covariance matrix (nc, nc).
        
    Returns:
        Tensor: Correlated noise (nt, nc, 1, na, nr) on same device as covar.
    """

    # Generating complex white noise
    kdata_shape = list(kdata_shape)
    noise_white = torch.randn(kdata_shape, device=noise_covar.device)
    noise_white = noise_white[:, 0:1, ...] + 1j*noise_white[:, 1:2, ...]
    noise_white = rearrange(noise_white, '1 1 nc na nr nt -> nt na nr nc 1')

    # Generating correlated noise
    L = torch.cholesky(noise_covar)
    L = rearrange(L, 'nt nc1 nc2 -> nt 1 1 nc1 nc2')
    noise_corr = torch.matmul(L, noise_white)
    noise_corr = torch.stack((noise_corr.real, noise_corr.imag))
    noise_corr = rearrange(noise_corr, 'ncplx nt na nr nc 1 -> 1 ncplx nc na nr nt')

    return noise_corr


def krad_snr(kdata, ktraj, npcom=100, osamp=1):
    """
    Estimate SNR from radial k-space data wher the noise power is
    estimated from the edges of the k-space spokes. In this implementation,
    it is assumed that the equal number of spokes are binned in each 
    temporal frame with the same k-space trajectory.

    Args:
        kdata (torch.Tensor): Radial k-space data with shape
                                    (1, ncplx=2, ncoils, nspokes, nr, nt).
        ktraj (torch.Tensor): Stacked radial k-space trajectory
                                    (1, ndim=2 (x and y-axis), nspokes, nr).
        noise_mean (float): Mean of Gaussian noise (typically 0.0).
        npcom (int, optional): Number of simulations for compensation term
                               estimation. Defaults to 100.

    Returns:
        snr (torch.Tensor): Estimated SNR for each frame (nt,).
        ksignal_power (torch.Tensor): Estimated signal power from the central
                                      region of radial k-space (nt,).
        knoise_power (torch.Tensor): Estimated noise power from the edges
                                     of radial k-space (nt,).
    """

    # General Initializations
    _, _, ncoils, nspokes, nr, nt = kdata.shape
    ksignal_area_fraction = 0.90
    kedge = 3  # Number of spokes to consider as noise edges
    rlim = int(nr-(ksignal_area_fraction*nr))
    
    # Estimate noise from the outer edges of radial k-space
    knoise = kdata.clone()
    knoise = torch.cat((knoise[..., :kedge, :], knoise[..., -kedge:, :]), -2)

    ########################################################

    # Calculating noise covariance matrix
    knoise_cmplx = (knoise[:, 0, ...] + 1j * knoise[:, 1, ...]).clone()
    noise_vec = rearrange(knoise_cmplx, '1 nc na nsamp nt -> (na nsamp) nt nc 1')
    noise_covar = (noise_vec @ noise_vec.transpose(-1,-2).conj()).mean(0)/2

    # Calculate noise power
    one_vec = torch.ones((nt, ncoils, 1), device=kdata.device, dtype=knoise_cmplx.dtype)
    knoise_power = (one_vec.transpose(-1,-2).conj() @ noise_covar @ one_vec).squeeze().real

    ########################################################
    # knoise_std = knoise.std((0, 1, 3, 4))
    # knoise_power = (knoise_std**2).sum((0))
    
    # Calculate ramp filter response
    ktraj = rearrange(ktraj,
                      '1 ncplx nspokes nr -> 1 ncplx 1 nspokes nr 1',
                      nspokes=nspokes)
    kradius = magnitude(ktraj).unsqueeze(1).sqrt()
    
    # Compensation term estimation
    pcomp = torch.zeros([ncoils, nt], device=kdata.device)
    noise_std_tensor = rearrange(
        (knoise_power/ncoils).sqrt(), 'nt -> 1 1 1 1 1 nt'
        ) * torch.ones(kdata.shape, device=knoise_power.device)
    for _ in range(npcom):
        # knoise_comp = add_gaussian_noise(
        #                     torch.zeros(
        #                             kdata.shape,
        #                             device=kdata.device
        #                                     ),
        #                     mean=noise_mean,
        #                     std=noise_std_tensor
        #                                     )
        knoise_comp = kspace_corr_noise(kdata.shape, noise_covar)
        knoise_comp[..., :rlim, :], knoise_comp[..., -rlim:, :] = 0, 0
        knoise_comp_ramp_mag = (magnitude(knoise_comp*kradius))
        pcomp += ((knoise_comp_ramp_mag**2).sum((0, 2, 3)) * (1/(2*nspokes)))
    pcomp = pcomp/npcom

    # Extract central region for signal (zero out edges)
    ksignal = kdata.clone()
    ksignal[..., :rlim, :], ksignal[..., -rlim:, :] = 0, 0

    # Compensate and estimate signal power
    # FFT normalization in kbNUFFT MR operator is 2D by default. Multiplying
    # the energy term with nr adjusts it for 1D Radon projections.
    # Also it is necessary to adjust for oversampling factor as otherwise it
    # yields higher signal power values.
    ksignal_ramp_mag = (magnitude(ksignal*kradius))
    ksignal_energy_coil = (
        ((ksignal_ramp_mag**2).sum((0, 2, 3)) * (1/(2*nspokes))) - pcomp
        ) * nr
    ksignal_power_coil = ksignal_energy_coil/((nr*osamp)**2)
    ksignal_power = ksignal_power_coil.sum((0))

    # Calculate SNR (in dB)
    snr = 10*torch.log10(ksignal_power/knoise_power)

    return snr, ksignal_power, knoise_power
