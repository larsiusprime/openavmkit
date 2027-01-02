# Getting Started

## Choose your path

OpenAVMKit can be used three ways. Pick the one that fits, then follow the corresponding install option below.

- **Notebook user** — you want to run the pipeline notebooks on a locality (assess, clean, model, evaluate). Most users start here. After install, do the [smoke test below](#smoke-test-with-sample-data) to confirm everything works, then jump to the [tutorial](tutorial.md) for an end-to-end walkthrough of building a jurisdiction from your own data.
- **Python library user** — you want to import `openavmkit` modules into your own Python code (analysis scripts, custom pipelines, dashboards). After install, see [The Basics → Code modules](the_basics.md#code-modules), then the [API reference](../api/index.md) for what's available.
- **Contributor / coding agent** — you want to extend OpenAVMKit. Install from Git (option 2 below), then read [AGENTS.md](https://github.com/larsiusprime/openavmkit/blob/master/AGENTS.md) at the repo root for conventions and gotchas, plus [CONTRIBUTING.md](https://github.com/larsiusprime/openavmkit/blob/master/CONTRIBUTING.md) for the PR workflow.

## What each install gives you

OpenAVMKit's own requirements are only what it needs to run. The tools for notebooks and for testing are installed separately, so a script or an app that uses OpenAVMKit doesn't carry them:

| You want to… | Install | What it adds |
|---|---|---|
| Use the library in your own Python code | `pip install openavmkit` (PyPI), or `pip install -e .` (Git) | OpenAVMKit and the libraries it runs on |
| Run the pipeline notebooks | the above, then `pip install jupyter`, plus the extras for any models your settings run (below) | Jupyter, which brings IPython: tables show as rich tables in a notebook |
| Sync a locality with cloud storage (`cloud_sync`: Azure, Hugging Face, SFTP) | `pip install "openavmkit[cloud]"` | The cloud services' SDKs: `azure-storage-blob`, `huggingface-hub`, `paramiko` |
| Use the `ngboost` model | `pip install "openavmkit[ngboost]"` | `ngboost` |
| Use the `xgboost` model (and the xgboost and ensemble fill-in experiments) | `pip install "openavmkit[xgboost]"` | `xgboost` |
| Use the `catboost` model | `pip install "openavmkit[catboost]"` | `catboost` (with plotly and graphviz) |
| Run the test suite, or contribute | `pip install -e ".[dev]"` (Git only: the tests aren't in the PyPI package) | `pytest`, `ruff` and `ipython`, and every extra above |

The cloud SDKs and the NGBoost, XGBoost and CatBoost models are loaded only when used: without them, everything else works (LightGBM, the linear models, layered comps…), and `cloud_sync` says which extra to install. A model run checks first: if your settings name a model whose engine isn't installed, it stops before training anything and gives the one command that installs every missing engine. To install everything: `pip install "openavmkit[cloud,ngboost,xgboost,catboost]"`.

Outside a notebook (a script, a terminal), OpenAVMKit prints its tables as plain text; it doesn't need IPython. Up to 0.7.0, `ipython`, `pytest` and `pipreqs` were OpenAVMKit's own requirements; they no longer are, so `pytest` in particular comes only with `[dev]`. (`layeredcompmodel` 0.3.1 no longer brings IPython either.)

## Option 1 - Install from PyPI

(recommended for most users)

You can install the latest stable release directly from PyPI without cloning the repository:

```bash
pip install openavmkit
```

This installs the library only. To run the notebooks, also [install Jupyter](#running-jupyter-notebooks).

## Option 2 - Install from Git

### Setting up Python Environment

Follow these steps to install and set up `OpenAVMKit` on your local environment.

### 1. Clone the Repository

Start by cloning the repository to your local machine:

_(This command is the same on Windows, MacOS, and Linux):_
```bash
git clone https://github.com/larsiusprime/openavmkit.git
cd openavmkit
```

This command will clone the repository to your local machine, store it under a folder named `openavmkit/`, and then navigate to that folder.

### 2. Install Python

If you don't have Python on your machine, you'll need to install it.

OpenAVMKit requires **Python 3.11 or newer**; 3.11 and 3.12 are tested.

If you already have Python installed, but you're not sure which version of Python you have installed, you can check by running this command:

```bash
python --version
```

If you have Python installed, you should see the version number printed to the console.

If you don't have Python installed, you can get a supported version here:

- [Download Python 3.11.9](https://www.python.org/downloads/release/python-3119/)
- [Python 3.12 — pick the latest patch from the Python release page](https://www.python.org/downloads/)


If you have the wrong version of Python installed, you can download the correct version from one of the links above, and then install it. Be very careful to make sure that the new version of Python is available in your `PATH`. (If you don't know what the means, here is a [handy tutorial on the subject](https://realpython.com/add-python-to-path/)).


### 3. Set up a Virtual Environment

It's a good practice to create a virtual environment* to isolate your Python dependencies. Here's how you can set it up using `venv`, which is Python's built-in tool ("venv" for "virtual environment"):

_MacOS/Linux:_
```bash
python -m venv venv
source venv/bin/activate
```

_Windows:_
```bash
python -m venv venv
venv\Scripts\activate
```

*_On a typical computer, there will be other programs that are using other versions of python and/or have their own conflicting versions of libraries that `openavmkit` might also need to use. To keep `openavmkit` from conflicting with your existing setup, we set up a 'virtual environment,' which is like a special bubble that is localized just to `openavmkit`. In this way `openavmkit` gets to use exactly the stuff it needs without messing with whatever else is already on your computer._

Let me explain a little bit what's going on here. The first command, `python -m venv venv`, _creates_ the virtual environment. You only have to run that once. The second command, the bit that ends with `activate`, is what actually _starts_ the virtual environment. You have to run that every time you open a new terminal window or tab and want to work on `openavmkit`.

You can tell that you are in the virtual environment, because your command prompt will change to show the name of the virtual environment, which in this case is `venv`. Here's how your command prompt will look inside and outside the virtual environment.

**Outside the virtual environment:**

_MacOS/Linux:_
```bash
/path/to/openavmkit$
```

_Windows:_
```bash
C:\path\to\openavmkit>
```

**Inside the virtual environment:**

_MacOS/Linux:_
```bash
(venv) /path/to/openavmkit$
```

_Windows:_
```bash
(venv) C:\path\to\openavmkit>
```

Take careful note that you are actually inside the virtual environment when running the following commands.

When you are done working on `openavmkit` and want to leave the virtual environment, you can run this command:

```bash
deactivate
```

And you will return to your normal command prompt.

### 4. Install dependencies

Install all third-party dependencies in one shot:

```bash
pip install -r requirements.txt
```

### 5. Install `openavmkit`

If you want to import and use the code modules directly, you must install the library.

First, make sure you've followed the above steps.

Then, in your command line environment, make sure you are in the top level of the `openavmkit/` directory. That is the same directory which contains the `setup.py` file.

Install the library from the checked-out source (editable mode is recommended for development), with the test and development tools:
```bash
pip install -e ".[dev]"
```

The "." in that command is a special symbol that refers to the current directory. So when you run `pip install .`, you are telling `pip` to install the library contained in the current directory. That's why it's important to make sure you're in the right directory when you run this command!

`[dev]` adds the tools for running the tests and working on the code: `pytest`, `ruff` and `ipython`. If you only want to use the library, `pip install -e .` is enough, but you won't be able to [run the tests](#running-tests).

## Running Jupyter notebooks

Jupyter is a popular tool for running Python code interactively. We've included a few Jupyter notebooks in the `notebooks/` directory that demonstrate how to use `openavmkit` to perform common tasks.

To use the Jupyter notebooks, you'll first need to install Jupyter:

```bash
pip install jupyter
```

Jupyter brings IPython with it, which OpenAVMKit uses to show tables richly inside a notebook; nothing else is needed.

With Jupyter installed, you can start the Jupyter notebook server* by running this command:

```bash
jupyter notebook
```

_*What's a "Jupyter notebook server?" Well, a "server" is any program that talks to other programs over a network. In this case the "network" is just your own computer, and the "other program" is your web browser. When you run `jupyter notebook`, you're starting a server that talks to your web browser, and as long as it is running you can use your web browser to interact with the Jupyter notebook interface._

When you run `jupyter notebook`, it will open a new tab in your web browser that shows a list of files in the current directory. You can navigate to the `notebooks/` directory and open any of the notebooks to start running the code.

## Running tests

To ensure everything is working properly, you can run the test suite. This will execute all unit tests from the `tests/` directory.

The tests need the development tools, which aren't installed with OpenAVMKit itself. If you installed with plain `pip install -e .`, add them first (from the top level of the `openavmkit/` directory):

```bash
pip install -e ".[dev]"
```

Then run the tests using `pytest`:

```bash
pytest
```

This will run all the unit tests and provide feedback on any errors or failed tests.

## Smoke test with sample data

Okay, you've got the library installed, and you have notebooks running. Before tackling your own jurisdiction, do this 10–15 minute smoke test to confirm everything works and to see what successful output looks like at each stage.

First, you need to download an example dataset to work with. The Center for Land Economics has provided one based off of public domain data posted freely on local government websites. Let's download it.

You do NOT need an account or any login credentials, and there is nothing to configure: the example's settings come with OpenAVMKit, and its data is downloaded from public storage.

### 1. Choose the example

Launch the jupyter environment, and open the first notebook, `01-assemble.ipynb`.

In the second cell, say which locality you're working on, and where its data comes from:

```python
locality = "us-nc-guilford"
data_source = "example"
```

There are two examples:

| Locality | What it's good for | Download |
| -------- | ------------------ | -------- |
| `us-nc-guilford` | Guilford County, North Carolina. A whole county, and the one the tutorial follows | about 480 MB |
| `us-va-petersburgcity` | The City of Petersburg, Virginia. Small, so everything runs faster | about 20 MB |

`data_source` has no default: you always say which of these you mean, and nothing else is used.

| I want to... | `data_source` | What it does |
| ------------ | ------------- | ------------ |
| Try one of our examples | `"example"` | Downloads it. Never uploads anything |
| Work on my own data, kept in my own cloud storage | `"my_cloud"` | Syncs with the cloud named in the locality's `cloud.json`. See [Your own cloud storage](#your-own-cloud-storage) |
| Work on files that are already on this computer | `"local"` | Downloads and uploads nothing |

The locality's name never decides. If you work for Guilford County, `us-nc-guilford` with `"my_cloud"` is your own data, and the example isn't downloaded.

### 2. Download the data

Run all the cells from the top, up to and including the one that reads `init_notebook(locality)`:

![](../assets/images/jupyter_05.png)

Note that the system has created a folder for your locality on your local disk. The exact location will depend on where you installed openavmkit.

Next, run the cell that calls `get_data(locality, data_source)`. When it says the example is ready, your `notebooks/pipeline/data/us-nc-guilford/` folder has two folders inside it:

- `in/` --> contains all your input files, including `settings.json`
- `out/` --> will contain all the output the notebook files generate

Now you have everything you need to run the basic notebooks on the test data! From here you should be able to just run the notebooks themselves.

#### Changing an example

You can change anything in `in/`, such as `settings.json`. Each time the `get_data` cell runs with `"example"`:

| Your file | What happens |
| --------- | ------------ |
| Missing | It's downloaded |
| Unchanged since it was downloaded | It's updated, if your version of OpenAVMKit has a newer one |
| Edited, or there before you first downloaded the example | It's kept, and the cell names it |
| One you added | Nothing |

- To get an original back, delete your copy and run the cell.
- Settings you edited are not merged with a newer version's. To see what changed, compare yours with [the example's](https://github.com/larsiusprime/openavmkit/tree/master/openavmkit/resources/examples).
- To make it a project of your own, set `data_source` to `"local"`, or to `"my_cloud"` to keep it in your own cloud storage. The example is then never downloaded over it, or added to it.
- If you set the example up with an earlier version of OpenAVMKit, delete its `cloud.json`, and rename the folder to start afresh with the current data. `"example"` stops if there is a `cloud.json`, because the folder might hold your own work.

You can switch between localities by editing the name of the locality variable at the top of each notebook. If you do this, be sure to reset and clear the notebook after changing the locality.

Without the notebooks, the same download is:

```python
from openavmkit.examples import get_example
get_example("us-va-petersburgcity", "some/folder")
```

**Once this works**, you've confirmed your install is healthy and you've seen what a successful run looks like end-to-end. Now go to **[Build a jurisdiction from scratch](tutorial.md)** — the real walkthrough for onboarding your own data.

## Your own cloud storage

You can keep a locality's input files in cloud storage that you control, and share them with your colleagues. Set `data_source = "my_cloud"` in the first notebook to use it.

Install the cloud extra first: `pip install "openavmkit[cloud]"`, or `pip install -e ".[cloud]"` from a clone (the Docker image and `[dev]` already include it).

Three cloud service types are supported currently:

- Azure
- HuggingFace
- SFTP

Here is a high level overview of what you must do to connect to your own cloud service:

- Create a file to store your login credentials in
- Add your service-specific credentials to the file
- Point the locality's `cloud.json` file at the appropriate service and container, and say there whether you may upload


### 1. Create your `.env` file

Create a plain text file in which to store your connection credentials. This file should be named `.env` and should be placed inside the `notebooks/` directory within the openavmkit directory.

**Notes**: 

1. The file goes in `notebooks/.env`, *not* inside any individual folder inside `notebooks/`! 
2. Make sure you **don't commit your `.env` file** to your repository or share it with anyone else, as it will contain your sensitive login information! (We've already set up a `.gitignore` rule to exclude this file from being accidentally uploaded anywhere, but make sure you don't override that).

The .env file should consist of key/value pairs, encoded in this kind of format:
```
KEY=something
ANOTHER_KEY=apples
YET_ANOTHER_KEY=oranges
```

Here is a short specification of supported key/value pairs in the `.env` file for cloud sync purposes:

Azure:

`AZURE_STORAGE_CONNECTION_STRING`: a string  

HuggingFace:

`HF_TOKEN`: a string  

SFTP:

`SFTP_HOSTNAME`: a string  
`SFTP_PORT`: an integer  
`SFTP_USERNAME`: a string  
`SFTP_PASSWORD`: a string  

Save the file and make sure it's located at `notebooks/.env` in your openavmkit repository. 

### 2. Write your `cloud.json` file

It goes in the locality's folder, such as `notebooks/pipeline/data/us-nc-guilford/cloud.json`. For your own Azure container, say:

```json
{
    "type": "azure",
    "access": "read_write",
    "azure_storage_container_name": "my-container"
}
```

Here is a short specification of the `cloud.json` file:

`"type":` `"azure"`, `"huggingface"`, or `"sftp"`  
`"access":` `"read_only"` (only download) or `"read_write"` (download, and upload your changes). Required, and for this locality only

Azure:

`"azure_storage_container_url"`: a string, representing a public Azure container endpoint  
`"azure_storage_container_name"`: a string, representing a non-public Azure container name  

*NOTE: if you have a public Azure container configured, make sure the access level is set to 'Container' and not 'Blob'. The former supports list access, which is necessary for OpenAVMKit to use it.*

HuggingFace:

`"hf_repo_id"`: a string, representing the identifier of the HuggingFace repository  
`"hf_revision"`: a string, representing the revision (kinda like a "branch") of the HuggingFace repository  

SFTP:

*For now, all SFTP settings, other than setting the type to "sftp", must be configured through the .env file*  

Instructions on how to setup up accounts/credentials on these services is beyond the scope of this documentation. See those platform's official documentation for up to date details.

### 3. Syncing the data

Set `data_source = "my_cloud"` and run the `get_data` cell in the first notebook. It first says which cloud it's using, whether it may upload, and every file it will copy. Then:

| The file | What happens |
| -------- | ------------ |
| Is only on the cloud | It's downloaded |
| Is only on your computer | It's uploaded |
| Changed on the cloud since the last sync | It's downloaded |
| Changed on your computer since the last sync | It's uploaded |
| Changed in both places, or differs and was never synced | **Nothing is copied.** It stops, and names the file |

With `"access": "read_only"` nothing is uploaded, and your own changes are kept.

When it stops, say which copy to keep, in a new cell. Then run the `get_data` cell again:

```python
cloud_sync(locality, keep_mine=["settings.json"])   # replaces the cloud's with yours
cloud_sync(locality, keep_cloud=["settings.json"])  # takes the cloud's, and saves yours in cloud_sync_backups/
```

You can name several files, or give `True` for all of them. To see what a sync would do without doing it, run `cloud_sync(locality, dry_run=True)`. To work without syncing for now, set `data_source` to `"local"`.

Dates are never used to decide which copy is right. What each file was at the last sync is recorded in `.cloud-sync.json`, beside `in/`, separately for each cloud. In a folder with no record yet, as from OpenAVMKit 0.8 or earlier, files that are the same are recorded, and any that differ are named. Files of the same size are downloaded once to compare them.

A download that is cut off leaves your file as it was. Sync again to get the new one.

Note that this doesn't handle the case where you've deleted files you no longer need. 
Deletions will not be synced, so you may need to manually remove files from both locations in order to keep them from coming back next time you sync.
