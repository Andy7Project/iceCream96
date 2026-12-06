## **ℹ️ Overview**

ANDY-7 is an autonomous drone simulation project focused on visual target detection, tracking, and guidance.  Using Airsim, the project aims to develop a system that identifies and tracks targets, as well as navigate towards them.  This iteration focuses on targeting simple targets, specifically balloons, although this system could be adapted to track more complex targets like other drones.

If you want to learn more about the development and capabilities of our project, check out our website: \[link\]

### **✍️ Authors**

Adrian Sherard: 

Matthew Martin: https\://github.com/MattMartinCS2026

Thomas McDaniel: https\://github.com/Asheseses

Sidharth Krishnan:

## **🚀 Usage**

1. Launch your Cosys-Airsim environment in Unreal Engine  
2. Start the simulation and verify that the drone spawns  
3. Run the Python script to connect to the simulation and control the drone

```sh
python drone.py
```

The drone will then execute its autonomous targeting logic.

## **⬇️ Installation**

### ***Prerequisites***

* ***OS:** Windows*  
* ***Python:** 3.14+*  
* ***Visual Studio:** 2026*  
* ***Unreal Engine:** 5.8*  
* ***Cosys-AirSim:** 3.5*

### ***Setup***

1. ***Install Python 3.14+** and verify the installation:*

```sh
python --version
```

2. ***Install Visual Studio 2026** with the following workloads:*  
   * *Game development with C++*  
   * *Desktop development with C++*  
3. *Include these optional components:*  
   * *Visual Studio Tools for Unreal Engine*  
   * *Visual Studio Debugger Tools for Unreal Engine*  
4. ***Install Unreal Engine 5.8** through the Epic Games Launcher.*  
5. ***Install Cosys-AirSim 3.5** using either the standalone executable or by building from source.*  
6. ***Set up a simulation environment** using the default Cosys-AirSim environment or a custom Unreal Engine environment. Ensure the Cosys-AirSim plugin is enabled.*  
7. ***Clone the repository:***

```sh
git clone https://github.com/Andy7Project/iceCream96
```

8. ***Copy `settings.json`** from the repository into:*

```
C:\Users\<User>\Documents\Airsim\
```

9. ***Download the model’s weights** using this link: [https\://drive.google.com/file/d/1m9y-9-WzNvGOuu6xaumlgkaF\_QSxWbc1/view](https://drive.google.com/file/d/1m9y-9-WzNvGOuu6xaumlgkaF_QSxWbc1/view)*  
10. ***Copy the model’s weights** into the same directory as spot\_and\_report.py*  
11. ***Launch the simulation** in Unreal Engine, then run `drone.py` from the cloned repository:*

```sh
python drone.py
```

### ***Verification***

*To confirm the installation is successful, launch the simulation and verify that a drone spawns in the environment. If no vehicle appears, check that the Cosys-AirSim plugin is enabled and that `settings.json` is in the correct directory.*
