// SPDX-License-Identifier: MIT
pragma solidity ^0.8.24;

import "@openzeppelin/contracts/token/ERC721/ERC721.sol";
import "@openzeppelin/contracts/token/ERC721/extensions/ERC721URIStorage.sol";
import "@openzeppelin/contracts/access/Ownable.sol";

/**
 * @title AuthSC (Authentication Smart Contract)
 * @notice Manages user identity, roles, and Soulbound Tokens (SBTs).
 */
contract AuthSC is ERC721, ERC721URIStorage, Ownable {
    
    address public zkpVerifierAddress;
    enum Role { NONE, PATIENT, DOCTOR }

    struct User {
        bool isVerified;
        Role role;
        uint256 sbtId;
    }
    
    mapping(address => User) public users;
    uint256 private _nextTokenId;

    event UserVerified(address indexed user, Role indexed role, uint256 indexed sbtId);
    event EmergencyAccessFlagged(address indexed doctor, address indexed patient, uint256 expiry);

    modifier onlyZkpVerifier() {
        require(msg.sender == zkpVerifierAddress, "Auth: Caller is not the ZKP verifier");
        _;
    }

    constructor(address initialOwner, address _verifier) ERC721("PolyMed Identity", "PMID") Ownable(initialOwner) {
        zkpVerifierAddress = _verifier;
    }
    
    function verifyAndMintSBT(address _user, Role _role, string memory _tokenURI) external onlyZkpVerifier {
        require(!users[_user].isVerified, "Auth: User is already verified");
        require(_role == Role.PATIENT || _role == Role.DOCTOR, "Auth: Invalid role for SBT");

        uint256 tokenId = _nextTokenId++;
        _safeMint(_user, tokenId);
        _setTokenURI(tokenId, _tokenURI);

        users[_user] = User({ isVerified: true, role: _role, sbtId: tokenId });
        emit UserVerified(_user, _role, tokenId);
    }
    
    function flagEmergencyAccess(address _doctor, address _patient) external onlyOwner {
        require(users[_doctor].role == Role.DOCTOR, "Auth: Not a doctor");
        require(users[_patient].role == Role.PATIENT, "Auth: Not a patient");
        
        uint256 expiry = block.timestamp + 1 hours; // EMERGENCY_ACCESS_DURATION
        emit EmergencyAccessFlagged(_doctor, _patient, expiry);
    }
    
    function isVerified(address _user) external view returns (bool) { return users[_user].isVerified; }
    function getRole(address _user) external view returns (Role) { return users[_user].role; }

    // --- Overrides to enforce Soulbound (Non-transferable) nature ---
    function _beforeTokenTransfer(address from, address to, uint256 /*firstTokenId*/, uint256 /*batchSize*/)
        internal
        virtual
        override(ERC721, ERC721URIStorage)
    {
        // The base function is empty, so no need to call super.
        // We just enforce our soulbound rule.
        require(from == address(0) || to == address(0), "SBT: Token is non-transferable");
    }

    function setZkpVerifierAddress(address _newVerifier) external onlyOwner {
        zkpVerifierAddress = _newVerifier;
    }

    // Required by Solidity for multiple inheritance
    function tokenURI(uint256 tokenId) public view virtual override(ERC721, ERC721URIStorage) returns (string memory) { return super.tokenURI(tokenId); }
    function supportsInterface(bytes4 interfaceId) public view virtual override(ERC721, ERC721URIStorage) returns (bool) { return super.supportsInterface(interfaceId); }
}