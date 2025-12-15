import open3d as o3d
import torch
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

def gen_3d(model, process_images):
    test_p = torch.rand(100, 3) * 2 -1
    pred_values = model(test_p).detach().numpy()

    point_cloud = o3d.geometry.PointCloud()
    point_cloud.points = o3d.utility.Vector3dVector(test_points.numpy())

    o3d.visualization.draw_geometries([point_cloud])

    evaluated(process_images=process_images)
    
    
def evaluated(process_images):
    ground_true_image = process_images[0]
    predicted_image = process_images[1]

    psnr_value = compute_psnr(ground_truth_image, predicted_image)
    ssim_value = compute_ssim(ground_truth_image, predicted_image)

    print(f"PSNR: {psnr_value:.2f}")
    print(f"SSIM: {ssim_value:.4f}")


def compute_psnr(image1, image2):
    return psnr(image1, image2, data_range=1.0)

def compute_ssim(image1, image2):
    return ssim(image1, image2, data_range=1.0, multichannel=True)

