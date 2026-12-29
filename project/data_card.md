# Data Card: Fashion-MNIST

## Source

- **Dataset:** Fashion-MNIST by Zalando Research.
- **Loaded with:** `torchvision.datasets.FashionMNIST`.
- **License:** MIT.

## Size

- **Images:** 70,000 grayscale images of 28 x 28 pixels.
- **Classes:** 10 (T-shirt/top, Trouser, Pullover, Dress, Coat, Sandal,
  Shirt, Sneaker, Bag, Ankle boot), equally represented.
- **Train:** 55,000 images.
- **Validation:** 5,000 images, taken from the original training set with
  a stratified split and seed 42.
- **Test:** the 10,000 official test images.
- **SHA256 hashes:** stored in `results/data_config.yaml`.

## Validation

All checks passed: number of rows, image shape, pixel type, label range
and blank images. No exact duplicates were found inside the training set
or between the training and test sets. The full output is in
`results/data_validation.txt`.

## Preprocessing

Pixels are scaled to 0-1 and normalized with the mean (0.2862) and
standard deviation (0.3531) of the training images only, so no
information from validation or test is used.

## Known biases and limitations

- The images are clean, centred product photos on a plain background.
  Real phone photos have other lighting, angles and backgrounds.
- The images are small and have no colour, so similar classes such as
  Shirt, T-shirt/top, Pullover and Coat are hard to separate.
- All products come from one European online shop, so clothing styles
  from other regions may be missing.

## Privacy concerns

The images show clothing products and contain no personal information.