import timm
import torchvision.models as tv_models
import inspect

def list_timm_models():
    return timm.list_models(pretrained=True)

def list_torchvision_models():
    # Grab only callables that are public model builders
    model_fns = []
    for name, fn in inspect.getmembers(tv_models, inspect.isfunction):
        if not name.startswith("_"):   # skip private
            model_fns.append(name)
    return sorted(model_fns)

if __name__ == "__main__":
    timm_models = list_timm_models()
    tv_models_list = list_torchvision_models()

    with open("available_models.txt", "w") as f:
        f.write("=== TIMM Models ===\n")
        for model in timm_models:
            f.write(f"{model}\n")

        f.write("\n=== Torchvision Models ===\n")
        for model in tv_models_list:
            f.write(f"{model}\n")

    print(f"Wrote {len(timm_models)} timm models and {len(tv_models_list)} torchvision models to available_models.txt")
