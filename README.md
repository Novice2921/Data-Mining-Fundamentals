# Data Mining Fundamentals Repository
This repository consists of 2 folders: `Apriori_FP` which contains a setup and source code for a program containing 3 algorithms: Brute Force, Apriori and FP-tree, and `Loan_Prediction`, which consists of machine learning algorithms to analyze a labelled dataset.

This README.md file will contain the tutorial on how to run both these folders in WSL/Linux and Windows environment. Each of the folders contain a separate README.md file which will go into detail about the file contents in that folder.

## Steps to setup in local environment

### 1. WSL/Linux Environment
A. The most important step is to make sure that we have python installed in the environment. So in order to check that, use this command: 

    sudo apt install python3 -y

The sudo is just to avoid any privilege restrictions and this command ideally would install the latest version of python3. And the -y is to answer Y(yes) directly to questions that come during package installing, and to save time. If you already have python installed, this step will tell you that, but we are making sure we have the appropriate starting package.

B. Import the repository with the following command:

    git clone https://github.com/Novice2921/Data-Mining-Fundamentals.git

Now go into the repostiry folder using:
    
    cd Data-Mining-Fundamentals

The folder will look like this:

    Data-Mining-Fundamentals
    ├── Apriori_FP
    ├── Loan_Prediction
    ├── README.md
    └── requirements.txt

The `requirements.txt` file contains all the packages needed for running both the folders. But before you could install those packages, a Python virtual environment needs to be created.

C. Now that we have Python, we can now start setting up the python environment. Use the following command to setup a Python Virtual Environment:

    python3 -m venv <environment_name>

This will create a python virtual environment of the name that you provide. In order to activate it, you can do 

    source <environment_name>/bin/activate 
or 
    . <environment_name>/bin/activate . 

(Keep in mind, for the second command, there is a dot with a space and then the rest of the command)

D. Once you have created the virtual environment, you just need to install the necessary packages that the program will use for the algorithms. All of the packages for both these folders are written in the `requirements.txt` file. So all you need to do is:

    pip install -r "requirements.txt"

There are a lot of packages so it will take some time to install all the packages, depending on the devices. But there are no prerequisites for any of these packages other than having python and running them in a python virtual environment.

E. Go into either of the folders using
    
    cd <folder_name>

and run the python file using

    python3 <file_name>.py

Depending on the folder ran, the program will either ask you for an input or will take time and slowly show the output. Refer to the README.md files inside the respective for more details.
