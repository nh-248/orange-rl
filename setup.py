from setuptools import setup
import os
from glob import glob

package_name = 'orange_rl'

setup(
    name=package_name,
    version='0.0.0',
    packages=[package_name, package_name + '.legacy'],
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'),
            glob('launch/*.launch.py')),
        (os.path.join('share', package_name, 'config'),
            glob('config/*.yaml')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='nh-248',
    maintainer_email='nh-248@users.noreply.github.com',
    description='RL-based orange approach planning',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [],
    },
)
