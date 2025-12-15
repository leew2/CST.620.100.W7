from model import *
from train import *
from nerfRecon import *
from view import *


def main():
    processed_images = getdata()
    model = get_nerf_model()
    model = train(model=model, dataset=processed_images, epochs=50)
    gen_3d(model=model, process_images=processed_images)

    pass


if __name__ == "__main__":
    main()
    print("process complete")