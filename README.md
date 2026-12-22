# GeoND neural network library examples.

This is a collection of examples using the [GeoND](https://geond.tech/) neural network library. The examples are meant as proofs-of-concept and involve taking an existing repository and then using paraboloid neuron layers to either improve the results and/or make a smaller and faster model. If you are interested in trying out the library on your own datasets, please refer to the ["How to use"](https://geond.tech/geond-docs/) section of the documentation. You can find download instructions here: [https://geond.tech/download/](https://geond.tech/download/).

## Experimental internal build
### geondpt for PyTorch

- [Modified linear layer gradients on WMT-ENFR](https://github.com/GeoND-tech/GeoND-gradmod-WMT-ENFR)

## Version 1.2
### geondpt for PyTorch
- [Paraboloid neuron layers on WMT-ENFR](https://github.com/GeoND-tech/GeoNDv1.2-WMT-ENFR)
- [Paraboloid neuron layers on Imagenet](https://github.com/GeoND-tech/GeoNDv1.2-Imagenet)
- [Paraboloid neuron layers on TinyStories](https://github.com/GeoND-tech/GeoNDv1.2-TinyStories)
- [Paraboloid neuron layers on CIFAR100](https://github.com/GeoND-tech/GeoNDv1.2-CIFAR100)

## Version 1.1
### geondpt for PyTorch
- [Paraboloid neuron layers on CIFAR100](https://github.com/GeoND-tech/GeoNDv1.1-CIFAR100)
- [Paraboloid neuron layers on CIFAR10](https://github.com/GeoND-tech/GeoNDv1.1-CIFAR10)

### geondtf for TensorFlow (not available yet)

## Version 1.0
### geondpt for PyTorch
- [Paraboloid neuron layers on CIFAR10](https://github.com/GeoND-tech/pytorch-cifar-paraboloid)

### geondtf for TensorFlow (not available yet)

## Performance

The performance of both the licensed and the free libraries (current version 1.1) can be measured by running [this python script](https://github.com/GeoND-tech/GeoND-examples/blob/main/performance/performance.py). The output of the script in our system is:

![Version 1.2 performance](performance/version1.2.png)

## Licence TL;DR

Our Library is available under 3 types of license: Free, Full and Academic.

### All licenses
- Provided as-is with standard disclaimers regarding warranty and liability.
- You CANNOT modify/reverse engineer compiled binaries.
- You CAN edit python source files for internal use and deployment/integration (redistribution is still subject to the license).
### Free license
- Prohibits commercial use.
- Allows use in AI competitions, even if they include monetary or other rewards.
- Slower runtime.
- May lack some functionalities.
### Full license
- Allows commercial use.
- Faster runtime.
- Receives new features before the Free version.
- Restricts concurrent training instances per license.
- Includes an Inference library that is unrestricted and DOES NOT check for license, for deployment in, e.g., self-driving cars.
### Academic license
- Prohibits commercial use.
- Discounted price for verified institutions.
- Same as Full license otherwise.
