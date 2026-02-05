from setuptools import setup, find_packages

setup(
    name="lemmaturk",
    version="0.1.0",
    description="Deep Learning based high-speed Turkish Lemmatizer",
    long_description=open("README.md").read() if open("README.md").read() else "Deep Learning based high-speed Turkish Lemmatizer",
    long_description_content_type="text/markdown",
    author="Mahmut",
    url="https://github.com/yourusername/lemmaturk", # Update this if you have a repo
    packages=find_packages(),
    install_requires=[
        "torch>=2.0.0",
        "numpy"
    ],
    package_data={
        # Include weight files in the package
        "lemmaturk": ["weights/*.pth", "weights/*.json"],
    },
    include_package_data=True,
    python_requires=">=3.8",
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Topic :: Text Processing :: Linguistic",
    ],
)
