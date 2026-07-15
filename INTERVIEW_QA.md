# 25 Interview Questions & Answers — CNN / Image Classification

### 1. What is a Convolutional Neural Network (CNN)?
A deep learning architecture designed for grid-like data (especially images) that uses convolutional layers to automatically learn spatial hierarchies of features — from simple edges to complex objects — instead of relying on manual feature engineering.

### 2. What is convolution in the context of CNNs?
A mathematical operation where a small filter (kernel) slides across the input image, computing a weighted sum at each position to produce a feature map that highlights where a specific pattern (edge, texture, color) occurs.

### 3. What is a kernel/filter?
A small matrix of learnable weights (e.g. 3×3) that performs convolution. Each filter learns to detect one specific pattern; a Conv2D layer with 32 filters learns 32 different patterns simultaneously.

### 4. What is stride?
The number of pixels the kernel moves at each step. Stride=1 scans densely; stride=2 skips pixels, producing a smaller output and reducing computation.

### 5. What is padding, and why is it used?
Padding adds a border (usually zeros) around the input so edge pixels are convolved as often as center pixels. `"same"` padding keeps output size equal to input; `"valid"` padding means no padding, so output shrinks.

### 6. What is pooling, and why do we use it?
A downsampling operation (commonly MaxPooling) that reduces the spatial dimensions of feature maps by keeping the most important value in each region. It reduces computation, controls overfitting, and adds slight translation invariance.

### 7. Why MaxPooling rather than AveragePooling?
MaxPooling keeps the strongest/most activated feature in a region, which tends to preserve the most discriminative signal (e.g. an edge or texture), whereas average pooling can dilute strong activations by blending them with weaker neighboring values.

### 8. What is the ReLU activation function, and why is it used?
`ReLU(x) = max(0, x)`. It introduces non-linearity cheaply and helps avoid the vanishing gradient problem that affects sigmoid/tanh, making deep networks easier to train.

### 9. What is Batch Normalization?
A technique that normalizes a layer's outputs (mean≈0, std≈1) within each mini-batch before passing them to the next layer, which stabilizes and speeds up training and provides mild regularization.

### 10. What is Dropout, and how does it prevent overfitting?
Dropout randomly deactivates a fraction of neurons during each training step, forcing the network to learn redundant, distributed representations instead of relying heavily on specific neurons. It's disabled automatically during inference.

### 11. What is overfitting, and how do you detect it?
Overfitting is when a model learns training data too specifically (including noise), performing very well on training data but poorly on unseen data. It's detected when training accuracy keeps rising while validation accuracy plateaus or drops.

### 12. What is underfitting?
When a model is too simple or undertrained to capture the underlying patterns in the data, resulting in low accuracy on both training and validation sets.

### 13. What is data augmentation, and why is it useful?
Artificially generating new training examples by applying transformations (rotation, flipping, zooming, shifting) to existing images. It increases effective dataset size and diversity, helping the model generalize better and reducing overfitting.

### 14. What does the Flatten layer do?
It reshapes a multi-dimensional feature map (height × width × channels) into a single 1D vector so it can be fed into fully-connected (Dense) layers.

### 15. What is a Dense (fully-connected) layer?
A layer where every input neuron is connected to every output neuron, typically used near the end of a network to combine extracted features into a final decision.

### 16. What is Softmax, and when is it used?
Softmax converts a vector of raw scores into a probability distribution (all values between 0-1, summing to 1). It's used in the output layer for multi-class, single-label classification problems.

### 17. Why use Categorical Crossentropy loss for this project?
Because the task is multi-class classification with one-hot-encoded labels ([1,0,0], [0,1,0], [0,0,1]) and a softmax output — categorical crossentropy directly measures the difference between the predicted probability distribution and the true one-hot label.

### 18. Why choose the Adam optimizer?
Adam combines the benefits of Momentum (smooths updates using past gradients) and RMSProp (adapts the learning rate per parameter), converging faster and more reliably than plain SGD for most deep learning tasks, with minimal tuning required.

### 19. What is an epoch vs. a batch vs. an iteration?
An **epoch** is one complete pass through the entire training dataset. A **batch** is a subset of the data processed together before one weight update. An **iteration** is one weight update (one batch processed).

### 20. What is the learning rate, and what happens if it's too high or too low?
It controls the step size of weight updates during optimization. Too high → training becomes unstable or diverges. Too low → training is very slow and may get stuck in a poor local minimum.

### 21. What is backpropagation?
The algorithm used to train neural networks: it computes the gradient of the loss with respect to every weight (via the chain rule) by propagating the error backward from the output layer to the input layer, then updates weights to reduce that error.

### 22. What is transfer learning, and why does it help here?
Reusing a model pretrained on a large dataset (e.g. MobileNetV2/ResNet50 on ImageNet) and adapting it to a new, smaller task by freezing its learned feature extractors and training only a new classification head. It gives higher accuracy with less data and training time, since the pretrained features (edges, textures, shapes) already generalize well.

### 23. What's the difference between MobileNetV2 and ResNet50?
MobileNetV2 is lightweight (uses depthwise-separable convolutions), designed for speed and mobile/edge deployment with fewer parameters. ResNet50 is deeper and uses residual (skip) connections to enable stable training of very deep networks, generally at higher accuracy but higher computational cost.

### 24. How do you evaluate a multi-class classification model?
Using a confusion matrix, and per-class precision (how many predicted-positive were correct), recall (how many actual-positive were found), F1-score (harmonic mean of precision & recall), plus overall accuracy — especially important when classes may be imbalanced.

### 25. Why use ImageDataGenerator's `flow_from_directory` instead of loading all images into memory manually?
It lazily loads and preprocesses images batch by batch directly from disk (resizing, normalizing, augmenting), which avoids memory overload for larger datasets and automatically infers class labels from folder structure.
