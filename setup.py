from setuptools import setup

setup(
    name='pse',
    version='1.0',
    packages=['pse', 'pse.roadmap'],
    url='',
    license='MIT',
    author='Frank Heinrich',
    author_email='fheinrich@cmu.edu',
    description='GP and Gridsearch Phase Space Exploration',
    install_requires=[
        'flask',
        'gpcam>=8.7.0',
        'matplotlib',
        'numpy',
        'pandas',
        'scipy',
    ],
    extras_require={
        'roadmap': [
            'aio-pika>=9.0',
            'roadmap-broker-client',
        ],
    },
)
