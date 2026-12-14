import numpy as np
import torch
import matplotlib.pyplot as plt
import scipy.ndimage
import deepwave
import argparse
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cdifffwi.classifier_free_guidance import *

# FWI related code
def normalize(vp, vmax=6500, vmin=1400):
    return (vp - vmin)/(vmax-vmin)*2.0 - 1.0

def denormalize(vp, vmax=6500, vmin=1400):
    return (vp + 1.0)/2.0*(vmax-vmin)+vmin

# FWI without manual gradient opearation
def fwi_inner(model_, model_mean, x_s, x_r, dx, dt, num_shots, source_amplitudes, receiver_amplitudes_true, num_epochs, lambda_,vmin=1400,vmax=6500):
    criterion = torch.nn.MSELoss()
    device = model_.device
    num_batches = 1
    model_copy = model_.clone().detach()
    model_smooth = model_mean.clone().detach().requires_grad_(True)
    num_shots_per_batch = int(num_shots / num_batches)
    prop = deepwave.scalar.Propagator({'vp': model_smooth}, dx)
    optimizer = torch.optim.Adam([{'params': [model_smooth], 'lr': 10}])
    num_batches = 1
    for epoch in range(num_epochs):
        epoch_loss = 0.0
        diff_loss = 0.0
        data_loss = 0.0
        optimizer.zero_grad()
        for it in range(num_batches):
            batch_src_amps = source_amplitudes.repeat(1, num_shots_per_batch, 1)
            batch_rcv_amps_true = receiver_amplitudes_true[:,it::num_batches].to(device)
            batch_x_s = x_s[it::num_batches].to(device)
            batch_x_r = x_r[it::num_batches].to(device)
            batch_rcv_amps_pred = prop(batch_src_amps, batch_x_s, batch_x_r, dt)
            ####### filtered data #########
            data_loss += criterion(batch_rcv_amps_pred, batch_rcv_amps_true)
            ###############################
            diff_loss = torch.mean(torch.pow(model_smooth-model_copy, 2))
            loss = lambda_ * data_loss 
            epoch_loss += loss.item()
            diff_loss += diff_loss.item()
            data_loss += data_loss.item()
            loss.backward()
        optimizer.step()
    return normalize(model_smooth.detach().unsqueeze(0).unsqueeze(0),vmax=vmax,vmin=vmin), epoch_loss, diff_loss, data_loss 

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Hyperparams')
    parser.add_argument('--num_shots', nargs='?', type=int, default=4, help='Number of shots')
    parser.add_argument('--device', nargs='?', type=str, default='cuda:3', help='Device')
    parser.add_argument('--data_root', type=str, default='/mnt/sda/Datasets/openfwi_velocity_model/', help='path to dataset')
    parser.add_argument('--result_folder_well', type=str, default='./results/20231014-160304/', help='path to save results') # well
    args = parser.parse_args()
    for arg in vars(args):
        print(format(arg, '<20'), format(str(getattr(args, arg)), '<')) 
    # Set parameters
    freq = 15
    dx = 10.0
    dt = 0.001 # 1ms
    nz = 64
    ny = 64
    nt = int(1.5 / dt) # 4s
    num_dims = 2
    num_shots = args.num_shots
    num_sources_per_shot = 1
    num_receivers_per_shot = 16
    source_spacing = 160.0
    receiver_spacing = 40
    
    model_unet = Unet(
        channels=1,
        dim = 64,
        num_classes=8,
        dim_mults = (1, 2, 4, 8),
        well_cond=True,
        use_spatial_transformer=False,
        context_dim=None,)
    
    gaussian_diffusion = GaussianDiffusion(
        model_unet,
        image_size = [64,64],
        timesteps = 1000,           # number of steps
        loss_type = 'l1'            # L1 or L2
    )
    
    trainer = Trainer(
        gaussian_diffusion,
        args.data_root,
        train_batch_size = 512,
        train_lr = 1e-4,
        train_num_steps = 200000,         # total training steps
        gradient_accumulate_every = 2,    # gradient accumulation steps
        ema_decay = 0.995,                # exponential moving average decay
        amp = True,                        # turn on mixed precision
        save_and_sample_every = 400,
        results_folder = args.result_folder_well,
        num_samples = 64,
    )
    
    trainer.load(40)
    trainer.ema.to(trainer.accelerator.device)
    device = trainer.accelerator.device
    
    vmax, vmin = trainer.xmax, trainer.xmin
    print(f'Velocity range from {vmin} to {vmax}')
    
    
    # Create arrays containing the source and receiver locations
    # x_s: Source locations [num_shots, num_sources_per_shot, num_dimensions]
    # x_r: Receiver locations [num_shots, num_receivers_per_shot, num_dimensions]
    x_s = torch.zeros(num_shots, num_sources_per_shot, num_dims)
    x_s[:, 0, 1] = torch.arange(num_shots).float() * source_spacing
    x_s[:, 0, 0] += dx
    x_r = torch.zeros(num_shots, num_receivers_per_shot, num_dims)
    x_r[:,:,0] += dx
    x_r[0, :, 1] = torch.arange(num_receivers_per_shot).float() * receiver_spacing
    x_r[:, :, 1] = x_r[0, :, 1].repeat(num_shots, 1)
    
    source_amplitudes_true = (deepwave.wavelets.ricker(freq, nt, dt, 1/freq)
                          .reshape(-1, 1, 1)
                          .repeat(1, num_shots, num_sources_per_shot))
    
    model_true = np.load("./data/vel3_1_0.npy")
    model_true = model_true.reshape(500,70,70)[46,:64,:64]
    model_true = torch.Tensor(model_true) # Convert to a PyTorch Tensor
    
    prop = deepwave.scalar.Propagator({'vp': model_true.to(device)}, dx)
    receiver_amplitudes_true = prop(source_amplitudes_true.to(device),x_s.to(device),x_r.to(device), dt).cpu() 
    
    model_init = scipy.ndimage.gaussian_filter(model_true.cpu().detach().numpy(),
                                           sigma=20)
    model_init = torch.tensor(model_init)
    model_init[:2,:] = model_true[:2,:]
    model = model_init.clone()
    model = model.to(device)
    model.requires_grad = True
    source_amplitudes_init = (deepwave.wavelets.ricker(freq, nt, dt, 1/freq)
                          .reshape(-1, 1, 1))
    source_amplitudes = source_amplitudes_init.clone()
    source_amplitudes = source_amplitudes.to(device)
    
    ##### fwi
    fwi_dict = {'x_s':x_s, 'x_r': x_r, 'dx': dx, 'dt': dt, 'num_shots': num_shots, 'source_amplitudes': source_amplitudes, 'receiver_amplitudes_true': receiver_amplitudes_true, 'num_epochs': 30}
    timesteps=1000

    well_index_num = 25
    well_index = torch.randint(20,44,(1,)).long() * 0 + well_index_num # well index =25
    well_data = normalize(model_true[:,well_index].reshape(1,64),vmin=vmin,vmax=vmax)
    well_log = (well_data, well_index)
    well_log = (well_log[0].to(trainer.accelerator.device), well_log[1].to(trainer.accelerator.device)) if well_log is not None else None
    
    class_label = 0
    classes = class_label * torch.ones([1]).long().to(device)
    model_diff ,loss_fwi_diffusionFWI= trainer.ema.ema_model.sample_w_init(classes, image_size=64, batch_size=1, channels=1, init_time_step=700, img=normalize(model.clone().detach(),vmin=vmin, vmax=vmax).unsqueeze(0).unsqueeze(0),scaling_g_fwi=None, scaling_m_fwi=1.0,  fwi_dict=fwi_dict, fwi_gradient=None, fwi_inner=fwi_inner, normalize_=normalize, denormalize_=denormalize, cond_scale=10.0, well_log=well_log, context=None,writer_tag=True, add_comment=f'Diffusion_CurveFaultA_vel3_1_0_46', vmin=vmin,vmax=vmax)
    np.save('./results/test/Diffusion_FWI_4shots_16receivers_m1_1000ts_20_start700_sigma20_1500_4500_class0_scale10_well25.npy',model_diff)