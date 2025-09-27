#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
train_woa.py

搜索6个超参数: alpha, mu, lamda, beta0, beta1, beta2

确保:
  1) alpha + mu = 100
  2) beta0 + beta1 + beta2 = 100
  3) alpha, mu, lamda, betaX ∈ [1, 100]

注意 lamda 仅需在 [1, 100] 范围内即可，无其他和的约束。
"""

import os
import time
import argparse
import matplotlib.pyplot as plt
from typing import Callable, Iterator
from pathlib import Path
import random
import numpy as np
from tqdm import tqdm
import torch
from torch import nn, Tensor
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torch.optim import Optimizer
from torch.optim.lr_scheduler import StepLR
from PIL import Image


from metric_new import calc_EN, calc_MS_SSIM


# =====================
from config import TrainConfig, load_config, load_dataset, load_model, load_optimizer
from dataset import parse_directory, Tensor_to_PIL, PIL_to_Tensor
from models.models import WEICMFusion, FuseInput, FuseOutput
from models.loss import ALL_Loss


############################
# 1.
############################
def parse_commandline():
    parser = argparse.ArgumentParser(description='train/test/evolve model')
    parser.add_argument('--train', action='store_true', default=False, help='train model (normal full training)')
    parser.add_argument('--test', action='store_true', default=False, help='test model')
    parser.add_argument('--evolve', action='store_true', default=False, help='run small-scale training + WOA evolve hyperparams, then do final training')
    return parser.parse_args()


def timer(fn: Callable):
   
    def wrapper(*args, **kwargs):
        start_time = time.time()
        ret = fn(*args, **kwargs)
        used_time = round(time.time() - start_time)
        minutes, seconds = divmod(used_time, 60)
        print(f'{fn.__name__} completed in {minutes}m {seconds}s')
        return ret
    return wrapper


def plot_loss(train_losses, valid_losses, save_path):

    plt.figure(figsize=(10, 6))
    plt.plot(train_losses, label="Train Loss", color='blue')
    plt.plot(valid_losses, label="Valid Loss", color='orange')
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.title("Training and Validation Loss")
    plt.legend()
    plt.grid(True)
    plt.savefig(save_path)
    plt.close()


def plot_convergence(best_fitness_per_gen, save_path):
 
    plt.figure(figsize=(12, 8))
    generations = range(1, len(best_fitness_per_gen) + 1)
    plt.plot(generations, best_fitness_per_gen, marker='o', linestyle='-', color='green', label='Best Fitness')
    plt.xlabel("Generation")
    plt.ylabel("Best Fitness (Validation Loss - EN - MS_SSIM)")
    plt.title("WOA Convergence Curve")
    plt.legend()
    plt.grid(True)
    plt.savefig(save_path)
    plt.close()
    print(f"Convergence plot saved to {save_path}")


############################
# 2. HYP_SPACE 
############################
# alpha, mu ∈ [1,500] and alpha + mu = 100
# lamda ∈ [1,100]
# beta0, beta1, beta2 ∈ [1,10] 
HYP_SPACE = {
    'alpha': (1, 499),    
    'mu':    (1, 499),     #
    'lamda': (1, 100),
    'beta0': (1, 10),
    'beta1': (1, 10),
    'beta2': (1, 10),
}


############################
# 3. WOA 
############################
class WhaleOptimization:
    """
    Implements the Whale Optimization Algorithm (WOA).
    """
    def __init__(self, opt_func, constraints, nsols, b=1, a=2, a_step=0.002, maximize=False):
     
        self._opt_func = opt_func
        self._constraints = constraints
        self._dim = len(constraints)  # 6 维
        self._sols = self._init_solutions(nsols)
        self._b = b
        self._a = a
        self._a_step = a_step
        self._maximize = maximize
        self._best_solutions = []

    def get_best_solution(self):
        """Return the best solution found so far."""
        if not self._best_solutions:
            return None
        return self._best_solutions[-1]

    def optimize(self):
        """Perform one iteration of WOA."""
    
        ranked_sol = self._rank_solutions()
        best_sol = ranked_sol[0]
        new_sols = [best_sol]

        for s in ranked_sol[1:]:
            r = np.random.uniform(0.0, 1.0)
            A = self._compute_A()
            C = self._compute_C()
            if r > 0.5:
                # encircling or search
                if np.linalg.norm(A) < 1.0:
                    # encircling
                    new_s = best_sol - A * C * (best_sol - s)
                else:
                    # search
                    rand_idx = np.random.randint(0, self._sols.shape[0])
                    rand_sol = self._sols[rand_idx]
                    new_s = rand_sol - A * C * (rand_sol - s)
            else:
                # spiral
                D = self._encircle_D(best_sol, s)
                l = np.random.uniform(-1, 1, self._dim)
                new_s = D * np.exp(self._b * l) * np.cos(2 * np.pi * l) + best_sol

       
            new_s = self._constrain_solution(new_s)
            new_sols.append(new_s)

        self._sols = np.vstack(new_sols)
        self._a = max(self._a - self._a_step, 0)

    def _init_solutions(self, nsols):
        """Initialize solutions uniformly randomly within constraints."""
        sols = np.array([
            np.random.uniform(low, high, nsols)
            for (low, high) in self._constraints
        ]).T  # (nsols, dim)

        for i in range(nsols):
            sols[i] = self._constrain_solution(sols[i])

        return sols

    def _constrain_solution(self, sol: np.ndarray) -> np.ndarray:
     
        lower_bounds = np.array([c[0] for c in self._constraints])
        upper_bounds = np.array([c[1] for c in self._constraints])
        sol = np.clip(sol, lower_bounds, upper_bounds)

        
        sol[0] = np.clip(sol[0], 1, 499)  
        sol[1] = 100 - sol[0] 

 
        sol[3] = np.clip(sol[3], 1, 10)
        sol[4] = np.clip(sol[4], 1, 10)
        sol[5] = np.clip(sol[5], 1, 10)

        return sol

    def _rank_solutions(self):
        """Evaluate and rank solutions based on fitness."""
        fitness = self._opt_func(self._sols)
        sol_fitness = list(zip(fitness, self._sols))
        ranked_sol = sorted(sol_fitness, key=lambda x: x[0], reverse=self._maximize)
        self._best_solutions.append(ranked_sol[0])
        return [s[1] for s in ranked_sol]

    def print_best_solutions(self):
        print('Generation Best Solution History:')
        print('([Fitness], [Solution])')
        for s in self._best_solutions:
            print(s)
        print('\nBest Solution:')
        print(self._best_solutions[-1])

    def _compute_A(self):
        r = np.random.uniform(0.0, 1.0, self._dim)
        return 2 * self._a * r - self._a

    def _compute_C(self):
        return 2 * np.random.uniform(0.0, 1.0, self._dim)

    def _encircle_D(self, best_sol, current_sol):
        C = self._compute_C()
        D = np.linalg.norm(np.multiply(C, best_sol) - current_sol)
        return D


############################
# 4. train
############################

@timer
def train_loop(model: WEICMFusion, criterion: nn.Module,
               trainloader: DataLoader, optimizer: Optimizer,
               accumulation_steps: int, device: torch.device) -> float:
    train_loss = 0.0
    model.train()
    
    for step, (vi, ir) in enumerate(tqdm(trainloader, desc="Training", leave=False), 1):
        inputs = FuseInput(vi.to(device), ir.to(device))
        outputs: FuseOutput = model(inputs)
        loss: Tensor = criterion(inputs, outputs)
        train_loss += loss.item()

        loss = loss / accumulation_steps
        loss.backward()

        if (step % accumulation_steps) == 0 or (step == len(trainloader)):
            optimizer.step()
            optimizer.zero_grad()
    
    average_loss = train_loss / len(trainloader)
    print(f"\nCompleted Train Loop: Average Loss = {average_loss:.4f}")
    return average_loss


def normalize_metrics(metrics: list) -> list:
 
    min_val = min(metrics)
    max_val = max(metrics)
    return [(metric - min_val) / (max_val - min_val) for metric in metrics]

@timer
def valid_loop(model: WEICMFusion, criterion: nn.Module,
               validloader: DataLoader, device: torch.device) -> tuple[float, float, float]:
    valid_loss = 0.0
    total_EN = 0.0
    total_MS_SSIM = 0.0
    count = 0
    model.eval()
    
    en_values = []  
    ms_ssim_values = []  
    loss_values = [] 

    with torch.no_grad():
        for step, (vi, ir) in enumerate(tqdm(validloader, desc="Validation", leave=False), 1):
            inputs = FuseInput(vi.to(device), ir.to(device))
            outputs: FuseOutput = model(inputs)
            loss: Tensor = criterion(inputs, outputs)
            valid_loss += loss.item()
            
           
            fu = outputs.fusion  
            EN = calc_EN(fu)
            MS_SSIM_val = calc_MS_SSIM(vi.to(device), ir.to(device), fu)

   
            en_values.append(EN)
            ms_ssim_values.append(MS_SSIM_val)
            loss_values.append(loss.item())

            total_EN += EN
            total_MS_SSIM += MS_SSIM_val
            count += 1
    
    
    normalized_EN = normalize_metrics(en_values)
    normalized_MS_SSIM = normalize_metrics(ms_ssim_values)
    normalized_loss = normalize_metrics(loss_values)

    average_loss = sum(normalized_loss) / count
    average_EN = sum(normalized_EN) / count
    average_MS_SSIM = sum(normalized_MS_SSIM) / count

    print(f"\nCompleted Validation Loop: Normalized Average Loss = {average_loss:.4f}, "
          f"Normalized Average EN = {average_EN:.4f}, Normalized Average MS_SSIM = {average_MS_SSIM:.4f}")
    
    return average_loss, average_EN, average_MS_SSIM



def checkpoint(model: nn.Module, alpha: float, mu: float, lamda: float, betas: tuple, mode="evolve"):
    folder_path = '/root/autodl-tmp/CMfused19/WOA_chaocan1/weight1'
    os.makedirs(folder_path, exist_ok=True)

    if mode == "train":
        filename = "train.pth"
    elif mode == "evolve":
        filename = "evolve.pth"
    else:
        filename = "model.pth"

    save_file = os.path.join(folder_path, filename)
    torch.save(model.state_dict(), save_file)
    print(f'Saved: {save_file} (alpha={alpha:.4f}, mu={mu:.4f}, lamda={lamda:.4f}, betas={betas}, mode={mode})')


def train(
    config: TrainConfig,
    device: torch.device,
    alpha: float,
    mu: float,
    lamda: float,
    betas: tuple,
    save_loss_plot_path: str
):
 
    print(f"[TRAIN]: alpha={alpha:.4f}, mu={mu:.4f}, lamda={lamda:.4f}, betas={betas}")

    model: WEICMFusion = load_model(config.model, device)
    print(f'Params: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}')

    criterion = ALL_Loss(alpha=alpha, mu=mu, lamda=lamda, betas=betas).to(device)

    trainloader, validloader = load_dataset(config.dataset)[:2]
    optim = load_optimizer(config.train.optimizer, model.parameters())
    lr_scheduler = StepLR(optim, step_size=50, gamma=0.5)
    accumulation_steps = config.train.accumulation_steps
    best_valid_fitness = float('inf')  # fitness = loss - (EN + MS_SSIM)

    print(f'Training <{model._get_name()}> on {device.type}')

    train_losses = []
    valid_fitness = []
    valid_losses = [] 
    for epoch in range(config.train.epochs):
        print(f"\nStarting Epoch {epoch+1}/{config.train.epochs}")
        train_loss = train_loop(model, criterion, trainloader, optim, accumulation_steps, device)
        train_losses.append(train_loss)

        lr_scheduler.step()
        current_lr = lr_scheduler.get_last_lr()[0]
        print(f'Epoch [{epoch+1}/{config.train.epochs}], LR={current_lr:.6f}, train_loss={train_loss:.4f}')

        valid_loss, valid_EN, valid_MS_SSIM = valid_loop(model, criterion, validloader, device)
        # 计算综合适应度
        fitness = valid_loss - (valid_EN + valid_MS_SSIM)
        valid_fitness.append(fitness)
        valid_losses.append(valid_loss)  
        print(f'Epoch [{epoch+1}/{config.train.epochs}], Fitness={fitness:.4f} '
              f'(loss={valid_loss:.4f} - EN={valid_EN:.4f} - MS_SSIM={valid_MS_SSIM:.4f}), '
              f'alpha={alpha:.4f}, mu={mu:.4f}, lamda={lamda:.4f}, betas={betas}')

        if fitness < best_valid_fitness:
            best_valid_fitness = fitness
            checkpoint(model, alpha, mu, lamda, betas, mode="evolve")
            print(f'  => New best fitness={fitness:.4f}, model saved!')
    
   
    if len(train_losses) and len(valid_losses):
        last_epoch = config.train.epochs
        fig_path = os.path.join(save_loss_plot_path, f'loss_plot_epoch_{last_epoch}.png')
        plot_loss(train_losses, valid_losses, fig_path)
        print(f"Loss plot saved to {fig_path}")


############################
# 5. small train
############################
@timer
def train_small(
    config: TrainConfig,
    device: torch.device,
    alpha: float,
    mu: float,
    lamda: float,
    betas: tuple,
    small_epochs: int = 3
) -> float:
  
    model: WEICMFusion = load_model(config.model, device)
    criterion = ALL_Loss(alpha=alpha, mu=mu, lamda=lamda, betas=betas).to(device)

    trainloader, validloader = load_dataset(config.dataset)[:2]
    optim = load_optimizer(config.train.optimizer, model.parameters())
    lr_scheduler = StepLR(optim, step_size=50, gamma=0.5)
    accumulation_steps = config.train.accumulation_steps

    for epoch in range(small_epochs):
        print(f"\nSmall-Train Epoch {epoch+1}/{small_epochs}")
        train_loop(model, criterion, trainloader, optim, accumulation_steps, device)
        lr_scheduler.step()

    valid_loss, valid_EN, valid_MS_SSIM = valid_loop(model, criterion, validloader, device)
    fitness = valid_loss - (valid_EN + valid_MS_SSIM)
    print(f"Small Training Completed. Validation Fitness: {fitness:.4f} (loss={valid_loss:.4f} - EN={valid_EN:.4f} - MS_SSIM={valid_MS_SSIM:.4f})")
    return fitness


def objective_function(solutions, config, device):

    nsols = solutions.shape[0]
    fitness = np.zeros(nsols)
    for i in range(nsols):
        alpha  = solutions[i, 0]
        mu     = solutions[i, 1]
        lamda  = solutions[i, 2]
        betas  = (solutions[i, 3], solutions[i, 4], solutions[i, 5])

        print(f"Evaluating sol {i+1}/{nsols}: "
              f"alpha={alpha:.4f}, mu={mu:.4f}, lamda={lamda:.4f}, betas={betas}")
        
        # 做小规模训练评估
        fitness[i] = train_small(config, device, alpha, mu, lamda, betas, small_epochs=2)
    return fitness


def evolve(config, device):
  
    constraints = [
        HYP_SPACE['alpha'],
        HYP_SPACE['mu'],
        HYP_SPACE['lamda'],
        HYP_SPACE['beta0'],
        HYP_SPACE['beta1'],
        HYP_SPACE['beta2']
    ]
    
    pop_size = 50  # Increase the population size to improve the search performance.
    woa = WhaleOptimization(
        opt_func = lambda sols: objective_function(sols, config, device),
        constraints = constraints,
        nsols = pop_size,
        b=1,
        a=2,
        a_step=2/100,
        maximize=False  #
    )
    n_iterations = 50  # Increase the generation size to improve the search performance.
    best_fitness_per_gen = []

    for gen in range(n_iterations):
        print(f"\n=== WOA_Generation {gen+1}/{n_iterations} ===")
        woa.optimize()
        best_solution = woa.get_best_solution()
        if best_solution:
            best_fitness, best_params = best_solution
            best_fitness_per_gen.append(best_fitness)
            print(f"  [Gen{gen+1}] Best Fitness={best_fitness:.4f}, Params={best_params}")
        else:
            print("  No solution found.")


    final_best = woa.get_best_solution()
    if final_best is None:
        raise ValueError("No best solution found during WOA optimization.")
    
    best_fitness, best_params = final_best
    best_alpha  = best_params[0]
    best_mu     = best_params[1]
    best_lamda  = best_params[2]
    best_betas  = (best_params[3], best_params[4], best_params[5])

    print(f"\nEvolution finished. Best Fitness={best_fitness:.4f}, "
          f"alpha={best_alpha:.4f}, mu={best_mu:.4f}, lamda={best_lamda:.4f}, betas={best_betas}\n")


    result_path = '/root/autodl-tmp/PR/result'
    os.makedirs(result_path, exist_ok=True)
    plot_convergence(best_fitness_per_gen, os.path.join(result_path, 'WOA_convergence_curve.png'))

    return best_alpha, best_mu, best_lamda, best_betas
############################
# 6. test
############################
def pad(vi: Tensor, ir: Tensor, patch_size: int):
    H, W = vi.shape[-2:]
    pad_h = 0 if (mod_h := H % patch_size) == 0 else patch_size - mod_h
    pad_w = 0 if (mod_w := W % patch_size) == 0 else patch_size - mod_w
    left, top = pad_w >> 1, pad_h >> 1
    right, down = pad_w - left, pad_h - top
    box = (left, right, top, down)
    vi = F.pad(vi, box, mode='reflect')
    ir = F.pad(ir, box, mode='reflect')
    return FuseInput(vi, ir), torch.Size((H, W))


def tensor_to_image(img: Tensor, size: torch.Size):
    H, W = size
    pad_h = img.size(-2) - H
    pad_w = img.size(-1) - W
    sh, sw = pad_h >> 1, pad_w >> 1
    cropped = img.squeeze(0)[:, sh:sh+H, sw:sw+W]
    return Tensor_to_PIL(cropped)


def test(config: TrainConfig, path: str, device: torch.device):
    save_path = Path(path)
    model: WEICMFusion = load_model(config.model, device)

    model_name = config.model.pretrained.split('/', 1)[-1].replace('/', '_').removesuffix('.pth')

    save_path = save_path.with_name(save_path.name + '-Test').joinpath(model_name)
    print(f'{save_path=}')
    os.makedirs(save_path, exist_ok=True)
    
    model = model.eval()
    with torch.no_grad():
        for (vi, ir, filename) in load_data(path):
            inputs, size = pad(vi.to(device), ir.to(device), config.model.params['patch_size'])
            output: FuseOutput = model(inputs)

            image: Image.Image = tensor_to_image(output.fusion, size)

            save_file = os.path.join(save_path, filename)
            image.save(save_file)
            print(f'saved: {save_file}{" " * 20}', end='\r')


def load_data(dir: str) -> Iterator[tuple[Tensor, Tensor, str]]:
    start_time = time.time()  

    if 'MSRS' in dir:
        msrs = Path(dir)
        with open(msrs.joinpath('labels.txt'), 'r') as fp:
            filenames = fp.read().splitlines()
            for filename in filenames:
                vi_file = msrs.joinpath('vi', filename)
                ir_file = msrs.joinpath('ir', filename)
                vi = PIL_to_Tensor(Image.open(vi_file).convert('L')).unsqueeze(0)  # type: ignore
                ir = PIL_to_Tensor(Image.open(ir_file).convert('L')).unsqueeze(0)  # type: ignore
                yield vi, ir, filename
    elif 'TNO' in dir:
        labels = parse_directory(dir)
        for item in labels:
            vi = PIL_to_Tensor(Image.open(item['vi']).convert('L')).unsqueeze(0)  # type: ignore
            ir = PIL_to_Tensor(Image.open(item['ir']).convert('L')).unsqueeze(0)  # type: ignore
            filename = os.path.basename(item['vi'])  
            yield vi, ir, filename
    elif 'Road' in dir:
        road = Path(dir)
        with open(road.joinpath('labels.txt'), 'r') as fp:
            filenames = fp.read().splitlines()
            for filename in filenames:
                vi_file = road.joinpath('vi', filename)
                ir_file = road.joinpath('ir', filename)
                vi = PIL_to_Tensor(Image.open(vi_file).convert('L')).unsqueeze(0)  # type: ignore
                ir = PIL_to_Tensor(Image.open(ir_file).convert('L')).unsqueeze(0)  # type: ignore
                yield vi, ir, filename
    elif 'LLVIP' in dir:
        road = Path(dir)
        with open(road.joinpath('labels.txt'), 'r') as fp:
            filenames = fp.read().splitlines()
            for filename in filenames:
                vi_file = road.joinpath('vi', filename)
                ir_file = road.joinpath('ir', filename)
                vi = PIL_to_Tensor(Image.open(vi_file).convert('L')).unsqueeze(0)  # type: ignore
                ir = PIL_to_Tensor(Image.open(ir_file).convert('L')).unsqueeze(0)  # type: ignore
                yield vi, ir, filename
    elif 'M3FD' in dir:
        road = Path(dir)
        with open(road.joinpath('labels.txt'), 'r') as fp:
            filenames = fp.read().splitlines()
            for filename in filenames:
                vi_file = road.joinpath('vi', filename)
                ir_file = road.joinpath('ir', filename)
                vi = PIL_to_Tensor(Image.open(vi_file).convert('L')).unsqueeze(0)  # type: ignore
                ir = PIL_to_Tensor(Image.open(ir_file).convert('L')).unsqueeze(0)  # type: ignore
                yield vi, ir, filename
                
    else:
        raise ValueError()
    
    end_time = time.time() 
    print(f"Data loading took {end_time - start_time:.2f} seconds.")

############################
# 7. 
############################
if __name__ == '__main__':
    start_time = time.time() 
    
    random.seed(42)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)

    args = parse_commandline()
    config_path = "/root/autodl-tmp/PR/config/model.yaml"
    config = load_config(config_path)

    save_loss_plot_path = "/root/autodl-tmp/PR/result"
    os.makedirs(save_loss_plot_path, exist_ok=True)
    config.result_path = save_loss_plot_path

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("Device:", device)

    if args.evolve:
      
        best_alpha, best_mu, best_lamda, best_betas = evolve(config, device)
       
        train(config, device,
              alpha=best_alpha, mu=best_mu, lamda=best_lamda, betas=best_betas,
              save_loss_plot_path=save_loss_plot_path)

    elif args.train:
       
        fixed_alpha = 66.3762
        fixed_mu    = 433.6238
        fixed_lamda = 22.1327    
        fixed_betas = (1, 10, 10)  
        train(config, device,
              alpha=fixed_alpha, mu=fixed_mu, lamda=fixed_lamda, betas=fixed_betas,
              save_loss_plot_path=save_loss_plot_path)

    elif args.test:
       
        config.model.pretrained ="/root/autodl-tmp/CMfused19/WOA_chaocan1/weight1/evolve.pth"
        assert os.path.isfile(config.model.pretrained), FileNotFoundError(config.model.pretrained)
        test(config, "/root/autodl-tmp/CMfused19/data/testdata/MSRS", device)
        test(config, "/root/autodl-tmp/CMfused19/data/testdata/TNO", device)
        test(config, "/root/autodl-tmp/CMfused19/data/testdata/Road", device)
        test(config, "/root/autodl-tmp/CMfused19/data/testdata/LLVIP", device)
        test(config, "/root/autodl-tmp/CMfused19/data/testdata/M3FD", device)
        print("Testing flow is not implemented in this snippet.")
    else:
        print("No action specified. Use --train, --test, or --evolve.")
    
    end_time = time.time() 
    print(f"Total execution time: {end_time - start_time:.2f} seconds.")
