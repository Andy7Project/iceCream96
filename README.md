ℹ️ Overview
ANDY-7 is an autonomous drone simulation project focused on visual target detection, tracking, and guidance.  Using Airsim, the project aims to develop a system that identifies and tracks targets, as well as navigate towards them.  This iteration focuses on targeting simple targets, specifically balloons, although this system could be adapted to track more complex targets like other drones.
If you want to learn more about the development and capabilities of our project, check out our website: [link]
✍️ Authors
Adrian Sherard: 
Matthew Martin: https://github.com/MattMartinCS2026
Thomas McDaniel: https://github.com/Asheseses
Sidharth Krishnan:
🚀 Usage
Launch your Cosys-Airsim environment in Unreal Engine
Start the simulation and verify that the drone spawns
Run the Python script to connect to the simulation and control the drone

python drone.py
The drone will then execute its autonomous targeting logic.
⬇️ Installation
Prerequisites
OS: Windows
Python: 3.14+
Visual Studio: 2026
Unreal Engine: 5.8
Cosys-AirSim: 3.5
Setup
Install Python 3.14+ and verify the installation:
python --version
Install Visual Studio 2026 with the following workloads:
Game development with C++
Desktop development with C++
Include these optional components:
Visual Studio Tools for Unreal Engine
Visual Studio Debugger Tools for Unreal Engine
Install Unreal Engine 5.8 through the Epic Games Launcher.
Install Cosys-AirSim 3.5 using either the standalone executable or by building from source.
Set up a simulation environment using the default Cosys-AirSim environment or a custom Unreal Engine environment. Ensure the Cosys-AirSim plugin is enabled.
Clone the repository:
git clone <repository-url>
Copy settings.json from the repository into:
C:\Users\<User>\Documents\Airsim\
Download the model’s weights using this link: https://drive.google.com/file/d/1m9y-9-WzNvGOuu6xaumlgkaF_QSxWbc1/view
Copy the model’s weights into the same directory as spot_and_report.py
Launch the simulation in Unreal Engine, then run drone.py from the cloned repository:
python drone.py
Verification
To confirm the installation is successful, launch the simulation and verify that a drone spawns in the environment. If no vehicle appears, check that the Cosys-AirSim plugin is enabled and that settings.json is in the correct directory.