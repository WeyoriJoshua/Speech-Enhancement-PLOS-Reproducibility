import torch.nn.functional as F

def log_magnitude_l1(enhanced_mag,clean_mag):
    return F.l1_loss((enhanced_mag+1).log(),(clean_mag+1).log())
