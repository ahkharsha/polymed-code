// SPDX-License-Identifier: MIT
pragma solidity ^0.8.24;

import "@openzeppelin/contracts/access/Ownable.sol";

contract IoTDataSC is Ownable {
    // Only authorized edge devices can submit data
    mapping(address => bool) public authorizedDevices;

    event IoTDataStored(address indexed patient, address indexed device, bytes32 indexed dataHash, string ipfsCid);

    constructor(address initialOwner) Ownable(initialOwner) {}

    function authorizeDevice(address _device) external onlyOwner {
        authorizedDevices[_device] = true;
    }

    function revokeDevice(address _device) external onlyOwner {
        authorizedDevices[_device] = false;
    }

    function storeIoTData(address _patient, bytes32 _dataHash, string memory _ipfsCid) external {
        require(authorizedDevices[msg.sender], "IoT: Device not authorized");
        emit IoTDataStored(_patient, msg.sender, _dataHash, _ipfsCid);
    }
}