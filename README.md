<div align="center">

# **अंतर्दृष्टि (Intraspection)**

  

*Know yourself, without becoming your thoughts.*

  

---

  

[Design, screenshots and verification](docs/visual-assets/README.md)

</div>

  
  

---

### Check out Live App:
[Intraspection](https://intraspection.onrender.com/)
  

## Machine learning for anxiety prediction

- **Anxiety prediction** uses one of five regression models to estimate a score from 18 inputs. Review the model metrics and adjust the example values.

## Assessments

- **Disparity calculator** compares current and desired ratings in 14 areas. Results include signed differences, mean scores and areas to consider.
- **Psychological profiling** groups 60 ratings into three temperament patterns according to W. H. Sheldon’s historical framework. Trait links open a Google search.

These exercises are intended for education and self-reflection. They cannot diagnose a condition.

## 🚀 Quick Start

  

### Prerequisites

- Python 3.12 recommended for the bundled models

- pip (Python package manager)

  

### Installation

  

**1. Clone or Download the Project**

```bash

git clone https://github.com/har5hdeep5harma/Intraspection  
cd Intraspection

```

  

**2. Install Dependencies**

```bash

python -m venv venv
# Activate with venv\Scripts\Activate.ps1 on Windows or source venv/bin/activate on Unix
python -m pip install -r requirements.txt

```

  

**3. Train the ML Models** *(Optional, overwrites the bundled models and metrics)*

```bash

python train_models.py

```

The trained files are already included.

  

**4. Run the Application**

```bash

python app.py

```

  

**5. Open in Browser**

```

http://localhost:5000

```

  

---

  

## 📁 Project Structure

  

```

Intraspection/

├── app.py                    
├── train_models.py            
├── requirements.txt           
├── Procfile                    
├── README.md                   
├── .gitignore                 
│
├── data/
│   └── anxiety_dataset.csv     
│
├── models/           # Five trained regressors and model_info.json
├── static/           # CSS, JavaScript, fonts and artwork
├── templates/        # Shared layout, home and three assessments
├── docs/visual-assets/
└── tests/browser.py


```

  

---

  

## 🛠️ Technology Stack

  

### Backend

Flask serves three JSON endpoints. The saved models use scikit-learn 1.7.2 and XGBoost 3.0.5. See requirements.txt for runtime dependencies.

### Frontend

Flask serves Jinja templates, CSS, JavaScript, original SVGs and local Newsreader and DM Sans fonts. Canvas 2D renders the projected sculpture. No frontend build is required.

## Dataset and model performance

The supplied `data/anxiety_dataset.csv` has 11,000 rows, 18 inputs and a 1–10 anxiety target. Training uses demographics, lifestyle ratings, physical indicators and mental health history. Occupations follow the alphabetical order of the training label encoder.

These figures come from [the bundled metadata](models/model_info.json). MAE is measured in score points. CV is mean R² across five training folds. None of these statistics establish clinical validity.

| Model | Test R² | MAE | CV |
|---|---:|---:|---:|
| Random Forest | 0.7764 | 0.8212 | 0.761 |
| XGBoost | 0.7647 | 0.8459 | 0.7454 |
| Gradient Boosting | 0.7733 | 0.83 | 0.756 |
| Support Vector Regression | 0.7258 | 0.8941 | 0.7079 |
| Neural Network | 0.7241 | 0.9137 | 0.7212 |

## 🔧 Usage Guide

  

### ML Anxiety Prediction

1. Navigate to **Anxiety Prediction** from the homepage

2. Select your preferred ML model

3. Fill in all 18 input fields (demographics, lifestyle, health)

4. Click **Estimate score**

5. View your predicted anxiety score and category

  

### Disparity Calculator

1. Navigate to **Disparity Calculator**

2. **Phase 1**: Rate your current state across 14 dimensions (1–7)

3. Continue through all three current-state steps

4. **Phase 2**: Rate your desired state for the same dimensions

5. Click **Calculate disparity**

6. View your disparity score and recommendations

  

### Psychological Profiling

1. Navigate to **Psychological Profiling** from the homepage

2. Rate yourself on 60 personality traits (20 sets × 3 traits)

3. Use sliders to indicate your trait levels (1–9)

4. Click ↗ next to any trait to learn more

5. Click **View profile**

6. View your personality balance score and analysis

  

---

  

## 🤝 Contributing

  

This is a complete, production-ready application. For modifications:

  

1. Fork the repository

2. Create a feature branch

3. Make your changes

4. Test thoroughly

5. Submit a pull request

  

---

  

## 📄 License

  

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.

  

---

  

## 🆘 Support

  

If you encounter any issues:

  

1. Activate your virtual environment and install requirements.txt as shown above.
2. Check that all five model files and model_info.json are present.
3. Use Python 3.12 to reproduce the tested environment.
4. Review terminal output for errors.

---

  

## 🎉 Acknowledgments

  

- **Dataset**: [Social Anxiety Dataset](https://www.kaggle.com/datasets/natezhang123/social-anxiety-dataset?select=enhanced_anxiety_dataset.csv)

- **ML Framework**: Scikit-learn & XGBoost

- **Design Inspiration**: Layered contours and scientific illustration

- **Psychology Framework**: W.H. Sheldon personality traits



  
---

## 🔒 Privacy & Ethics

- The browser sends answers to the Flask server on submission. The application has no answer database. Hosting infrastructure may log requests.
- Only the theme preference is saved by the site in local storage. Google trait searches send the trait text to Google when opened.

- For educational and research purposes only

- Always consult healthcare professionals for diagnosis and treatment


---

  

<div align="center">

  

**Built with Flask, scikit-learn, XGBoost, and modern web technologies** 🚀

  
</div>

