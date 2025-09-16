// SPDX-License-Identifier: MIT
pragma solidity ^0.8.24;

import "@openzeppelin/contracts/access/Ownable.sol";

/**
 * @title PolyMed
 * @author N Saran, Preetham Venkatram, A Harsha Kumar, Disha Daniel, Praveen Joe I R
 * @notice The main entry point and registry for the PolyMed ecosystem.
 */
contract PolyMed is Ownable {
    address public authContract;
    address public ehrDataContract;
    address public appointmentContract;
    address public prescriptionContract;
    address public daoGovernanceContract;
    address public defiLoanContract;
    address public iotDataContract;

    event ContractAddressUpdated(string indexed contractName, address indexed newAddress);

    constructor(address initialOwner) Ownable(initialOwner) {}

    function setAuthContract(address _address) external onlyOwner { authContract = _address; emit ContractAddressUpdated("Auth", _address); }
    function setEHRDataContract(address _address) external onlyOwner { ehrDataContract = _address; emit ContractAddressUpdated("EHRData", _address); }
    function setAppointmentContract(address _address) external onlyOwner { appointmentContract = _address; emit ContractAddressUpdated("Appointment", _address); }
    function setPrescriptionContract(address _address) external onlyOwner { prescriptionContract = _address; emit ContractAddressUpdated("Prescription", _address); }
    function setDAOGovernanceContract(address _address) external onlyOwner { daoGovernanceContract = _address; emit ContractAddressUpdated("DAOGovernance", _address); }
    function setDeFiLoanContract(address _address) external onlyOwner { defiLoanContract = _address; emit ContractAddressUpdated("DeFiLoan", _address); }
    function setIoTDataContract(address _address) external onlyOwner { iotDataContract = _address; emit ContractAddressUpdated("IoTData", _address); }
}