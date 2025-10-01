# End-to-End Wine Quality Prediction with MLflow and Hyperopt

## 🎯 Problem Statement and Project Goal

This project tackles the regression task of predicting the quality of white wine based on its chemical properties.

The primary goal, however, is not simply to build a predictive model, but to demonstrate a complete, end-to-end MLOps workflow. This project showcases my skills in systematically managing the machine learning lifecycle, including **experiment tracking**, **automated hyperparameter tuning**, **model versioning**, and **preparation for deployment**.

-----

## 💡 Solution Approach

I implemented a structured workflow that integrates a deep learning model with robust MLOps practices to ensure reproducibility and efficiency.

1.  **Data Preparation**: The Wine Quality dataset was loaded and split into training, validation, and test sets using Scikit-learn. Feature and target variables were separated, with the features being normalized within the model pipeline.
2.  **Model Architecture**: I constructed an Artificial Neural Network (ANN) using Keras, featuring an input layer, a normalization layer, one hidden `Dense` layer with a ReLU activation function, and a final `Dense` output layer with a single neuron for the regression task.
3.  **Automated Hyperparameter Tuning**: To find the optimal hyperparameters, I used **Hyperopt**, a powerful Bayesian optimization library. I defined a search space for the `learning_rate` and `momentum` of the SGD optimizer, allowing for an efficient and intelligent search process.
4.  **Experiment Tracking with MLflow**: The entire hyperparameter sweep was managed as a single parent run in MLflow. Each individual trial (a specific combination of hyperparameters) was logged as a **nested run**, recording the following for full traceability:
      * The specific hyperparameters (`learning_rate`, `momentum`).
      * The resulting performance metric (**Root Mean Squared Error**).
      * The trained model artifact itself, complete with a **model signature** and an **input example** to ensure reliable deployment.
5.  **Model Registration**: After the Hyperopt search identified the best-performing model based on the lowest validation loss, I registered it in the MLflow Model Registry under the name `wine quality` for versioning and easy access.

-----

## 🛠️ Technologies & Libraries

  * **MLOps & Experiment Tracking**: MLflow
  * **Hyperparameter Tuning**: Hyperopt
  * **Deep Learning**: TensorFlow, Keras
  * **Data Science & ML**: Scikit-learn, Pandas, NumPy

-----

## 📊 Dataset Description

This project utilizes the **White Wine Quality dataset**.

  * **Source**: The data was sourced directly from the public MLflow GitHub repository.
  * **Content**: The dataset consists of 4,898 samples and 12 columns. Eleven of these columns are physicochemical features (e.g., `fixed acidity`, `alcohol`, `density`), and the final column, `quality`, serves as the target variable for our regression model.
  * **Target**: The `quality` score is a numerical value, which I have treated as a continuous variable for this regression task. The dataset contains 7 unique quality scores.

-----

## 🚀 Installation & Execution Guide

To replicate this project, please follow these steps:

1.  **Clone the repository:**
    ```bash
    git clone <your-repository-url>
    cd <repository-folder>
    ```
2.  **Install the required dependencies:**
    ```bash
    pip install -r requirements.txt
    or
    pip install pandas scikit-learn mlflow tensorflow keras hyperopt
    ```
3.  **Start the MLflow Tracking Server:** Open a terminal and run the following command. This will launch the MLflow UI, which you can access at `http://127.0.0.1:5000`.
    ```bash
    mlflow ui
    ```
4.  **Run the Jupyter Notebook:** Execute the cells in the `ANN.ipynb` notebook. The script will automatically connect to the MLflow server, run the hyperparameter search, and log all results.

-----

## 📈 Key Results / Performance

The Hyperopt tuning process systematically searched for the best model configuration. The best-performing model achieved the following result on the validation set:

  * **Best Loss (Root Mean Squared Error)**: **0.766**

The full details of this run, including its specific hyperparameters and model artifact, can be found in the MLflow UI. The model from this run was then successfully registered for future use.

-----

## 🖥️ Sample Output

The following is a sample of the terminal output during the `fmin` execution, showing the progress of the Hyperopt search and the training of the model on different hyperparameter trials.

```
100%|██████████| 4/4 [00:25<00:00,  6.31s/trial, best loss: 0.7661668658256531]
```

-----

## 🧠 Additional Learnings / Reflections

This project was a deliberate exercise in applying modern MLOps principles to a classic machine learning problem. My primary focus was on the process and tooling rather than solely on model accuracy.

  * **Demonstrating Process Over Performance**: The use of a straightforward ANN was intentional. It allowed me to focus on building a robust, reproducible, and automated workflow, showcasing my understanding of the entire machine learning lifecycle.
  * **Efficient Optimization**: Implementing Hyperopt demonstrates my ability to move beyond basic grid search to more intelligent and efficient optimization techniques, which is critical for complex, real-world projects.
  * **Designing for Deployment**: By logging the model with a clear `signature` and `input_example`, I've created a versioned artifact that is not only tracked but is also validated and ready for the next step: deployment. This proactive approach is key to reliable MLOps.

-----

## 🙏 Acknowledgments

This project was developed as a learning exercise. The core concepts and MLOps workflow demonstrated here were heavily inspired by the excellent educational content provided by **Krish Naik** and **KRISHAI Technologies** on Udemy. Their clear instruction was instrumental in building the foundational skills for this project.

-----

## 👤 Author

  * **Mehran Asgari**
  * **Email:** [imehranasgari@gmail.com](mailto:imehranasgari@gmail.com)
  * **GitHub:** [https://github.com/imehranasgari](https://github.com/imehranasgari)

-----

## 📄 License

This project is licensed under the Apache 2.0 License.

-----

> 💡 *Some interactive outputs (e.g., plots, widgets) may not display correctly on GitHub. If so, please view this notebook via [nbviewer.org](https://nbviewer.org) for full rendering.*