import open3d as o3d
import torch

def gen_3d(model):
    test_p = torch.rand(100, 3) * 2 -1
    pred_values = model(test_p).detach().numpy()

    point_cloud = o3d.geometry.PointCloud()
    point_cloud.points = o3d.utility.Vector3dVector(test_points.numpy())

    o3d.visualization.draw_geometries([point_cloud])
    
    

