// SPDX-License-Identifier: MIT
pragma solidity ^0.8.24;

import "../interfaces/IAuth.sol";
import "@openzeppelin/contracts/access/Ownable.sol";

/**
 * @title EHRDataSC
 * @notice Manages storage of EHR metadata and patient-driven access control.
 */
contract EHRDataSC is Ownable {
    IAuth public authContract;

    struct EHRRecord {
        string ipfsCid;
        bytes32 dataHash;
        uint256 timestamp;
        address owner;
    }

    mapping(address => uint256[]) public patientRecords;
    EHRRecord[] public records;
    mapping(address => mapping(address => bool)) public accessPermissions;
    
    event RecordAdded(address indexed patient, uint256 indexed recordId, string ipfsCid);
    event AccessGranted(address indexed patient, address indexed doctor);
    event AccessRevoked(address indexed patient, address indexed doctor);

    constructor(address initialOwner, address _authContractAddress) Ownable(initialOwner) {
        authContract = IAuth(_authContractAddress);
    }

    modifier onlyVerifiedPatient() {
        require(authContract.getRole(msg.sender) == IAuth.Role.PATIENT, "EHR: Caller is not a patient");
        _;
    }

    function addRecord(string memory _ipfsCid, bytes32 _dataHash) external onlyVerifiedPatient {
        uint256 recordId = records.length;
        records.push(EHRRecord({ ipfsCid: _ipfsCid, dataHash: _dataHash, timestamp: block.timestamp, owner: msg.sender }));
        patientRecords[msg.sender].push(recordId);
        emit RecordAdded(msg.sender, recordId, _ipfsCid);
    }

    function grantAccess(address _doctor) external onlyVerifiedPatient {
        require(authContract.getRole(_doctor) == IAuth.Role.DOCTOR, "EHR: Target is not a doctor");
        accessPermissions[msg.sender][_doctor] = true;
        emit AccessGranted(msg.sender, _doctor);
    }
    
    function revokeAccess(address _doctor) external onlyVerifiedPatient {
        accessPermissions[msg.sender][_doctor] = false;
        emit AccessRevoked(msg.sender, _doctor);
    }

    function getRecord(uint256 _recordId) external view returns (string memory, bytes32, uint256) {
        EHRRecord storage record_ = records[_recordId];
        require(msg.sender == record_.owner || accessPermissions[record_.owner][msg.sender], "EHR: Access denied");
        return (record_.ipfsCid, record_.dataHash, record_.timestamp);
    }
}